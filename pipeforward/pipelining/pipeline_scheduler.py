from abc import ABC
from typing import (
    Any,
    Dict,
    Generic,
    List,
    Optional,
    Protocol,
    Tuple,
    TypeVar,
)

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader


from pipeforward.benchmark.benchmark_config import BenchmarkConfig
from pipeforward.benchmark.benchmark_manager import Benchmark
from pipeforward.pipelining._communication import (
    broadcast_metadata_tensor,
    init_tensor_from_metadata,
    read_metadata_tensor,
    recv_metadata_tensor,
    recv_tensor,
    send_metadata_tensor,
    send_tensor,
)
from pipeforward.pipelining.pipeline_stage import L, PipelineStage


P = TypeVar("P", bound=PipelineStage)


class ReadBatchFnType(Protocol):
    def __call__(
        self, batch: Tuple[Any, ...], device: torch.device
    ) -> Tuple[Tuple[Any, ...], Dict[Any, Any], torch.Tensor]: ...


class PipelineScheduler(ABC, Generic[L, P]):
    def __init__(
        self,
        stages: List[P],
    ):
        assert len(stages) > 1, "Less than two stages not supported!"
        assert (
            len(stages) <= dist.get_world_size()
        ), "More stages then nodes! Decrease number of stages or increase number of nodes!"
        self._stage = stages[dist.get_rank()]

        self._model_extra_params = [
            self._stage.get_additional_params() for i in range(self._stage.total_stages)
        ]
        self._eval_input_size: torch.Size = torch.Size([0])
        self._eval_input_dtype: torch.dtype = torch.int
        self._eval_target_size = torch.Size([0])
        self._eval_target_dtype = torch.int
        self._train_input_size: torch.Size = torch.Size([0])
        self._train_input_dtype: torch.dtype = torch.int
        self._train_target_size: torch.Size = torch.Size([0])
        self._train_target_dtype: torch.dtype = torch.int
        self._train_end_res_size: torch.Size = torch.Size([0])
        self._train_end_res_dtype: torch.dtype = torch.int
        self._eval_read_batch_fn: ReadBatchFnType = self._default_get_train_args
        self._train_read_batch_fn: ReadBatchFnType = self._default_get_train_args
        self._benchmark_config = BenchmarkConfig(enabled=False)

    def post_process_forward_eval_before_send(self, res: torch.Tensor) -> torch.Tensor:
        """
        Hook for processing the forward_eval result before sending to the next stage.

        Args:
            res (torch.Tensor): Result of the forward_eval pass

        Returns:
            (torch.Tensor): Postprocessed forward_eval result
        """
        return res

    def post_process_forward_eval_before_loss(self, res: torch.Tensor) -> torch.Tensor:
        """
        Hook for processing the forward_eval result before calculating the loss.

        Args:
            res (torch.Tensor): Result of the forward_eval pass

        Returns:
            (torch.Tensor): Postprocessed forward_eval result for loss function
        """
        return res

    def post_process_forward_train_before_send(self, res: torch.Tensor) -> torch.Tensor:
        """
        Hook for processing the forward_train result before sending to the next stage.
        This hook will not be called on the last stage before loss calculation.

        Args:
            res (torch.Tensor): Result of the forward_eval pass

        Returns:
            (torch.Tensor): Postprocessed forward_train result
        """
        return res

    def _calculate_train_comm_tensors(self):
        batch = next(iter(self._train_dataloader))
        args, kwargs, target = self._train_read_batch_fn(
            batch, device=self._stage.learner._device
        )

        self._train_target_size = target.shape[1:]  # Do not include batch dim
        self._train_target_dtype = target.dtype

        # First stage logic
        if self._stage.stage_nr == 0:
            res = self._stage.forward_train(
                *args, org_args=args, target=target, epoch=0, batch_nr=0, **kwargs
            )
            res = self.post_process_forward_train_before_send(res)
            # Send to next stage
            send_metadata_tensor(
                tensor=res,
                dst=1,
                device=self._stage.learner._device,
                name="First stage metadata",
                debug=False,
            )

            end_metadata_tensor = broadcast_metadata_tensor(
                src=self._stage.total_stages - 1,
                device=self._stage.learner._device,
            )
            self._train_end_res_size, self._train_end_res_dtype = read_metadata_tensor(
                end_metadata_tensor
            )

        # Last stage logic
        elif self._stage.stage_nr == self._stage.total_stages - 1:
            # Rcv output from previous stage
            metadata_tensor = recv_metadata_tensor(
                src=self._stage.stage_nr - 1,
                device=self._stage.learner._device,
                name="Last stage metadata",
                debug=False,
            )
            self._train_input_size, self._train_input_dtype = read_metadata_tensor(
                metadata_tensor, omit_batch_size=True
            )

            _in = init_tensor_from_metadata(
                metadata_tensor, device=self._stage.learner._device
            )
            res = self._stage.forward_train(
                _in, org_args=args, target=target, epoch=0, batch_nr=0, **kwargs
            )
            end_res = self._stage.get_loss(
                res, org_args=args, target=target, epoch=0, batch_nr=0, **kwargs
            )

            end_metadata_tensor = broadcast_metadata_tensor(
                src=self._stage.total_stages - 1,
                device=self._stage.learner._device,
                tensor=end_res,
            )
            self._train_end_res_size, self._train_end_res_dtype = read_metadata_tensor(
                end_metadata_tensor
            )

        # Intermediate stages logic
        else:
            metadata_tensor = recv_metadata_tensor(
                src=self._stage.stage_nr - 1,
                device=self._stage.learner._device,
                name="Last stage metadata",
                debug=False,
            )
            self._train_input_size, self._train_input_dtype = read_metadata_tensor(
                metadata_tensor, omit_batch_size=True
            )
            _in = init_tensor_from_metadata(
                metadata_tensor, device=self._stage.learner._device
            )

            res = self._stage.forward_train(
                _in, org_args=args, target=target, epoch=0, batch_nr=0, **kwargs
            )
            res = self.post_process_forward_train_before_send(res)

            send_metadata_tensor(
                res,
                dst=self._stage.stage_nr + 1,
                device=self._stage.learner._device,
                name="Intermediate stage metadata",
            )

            end_metadata_tensor = broadcast_metadata_tensor(
                src=self._stage.total_stages - 1,
                device=self._stage.learner._device,
            )
            self._train_end_res_size, self._train_end_res_dtype = read_metadata_tensor(
                end_metadata_tensor
            )

    def _calculate_eval_comm_tensors(
        self, *args, _single: bool, _target: Optional[torch.Tensor] = None, **kwargs
    ):
        if not _single and _target != None:
            self._eval_target_size = _target.shape[1:]
            self._eval_target_dtype = _target.dtype
        # First stage logic
        if self._stage.stage_nr == 0:
            res = self._stage.forward_eval(*args, org_args=args, **kwargs)
            res = self.post_process_forward_eval_before_send(res)
            # Send to next stage
            send_metadata_tensor(
                tensor=res,
                dst=1,
                device=self._stage.learner._device,
                name="First stage metadata",
                debug=False,
            )

        # Last stage logic
        elif self._stage.stage_nr == self._stage.total_stages - 1:
            # Rcv output from previous stage
            metadata_tensor = recv_metadata_tensor(
                src=self._stage.stage_nr - 1,
                device=self._stage.learner._device,
                name="Last stage metadata",
                debug=False,
            )
            self._eval_input_size, self._eval_input_dtype = read_metadata_tensor(
                metadata_tensor, omit_batch_size=not _single
            )

        # Intermediate stages logic
        else:
            metadata_tensor = recv_metadata_tensor(
                src=self._stage.stage_nr - 1,
                device=self._stage.learner._device,
                name="Last stage metadata",
                debug=False,
            )
            self._eval_input_size, self._eval_input_dtype = read_metadata_tensor(
                metadata_tensor, omit_batch_size=not _single
            )
            _in = init_tensor_from_metadata(
                metadata_tensor, device=self._stage.learner._device
            )

            res = self._stage.forward_eval(_in, org_args=args, **kwargs)
            res = self.post_process_forward_eval_before_send(res)

            send_metadata_tensor(
                res,
                dst=self._stage.stage_nr + 1,
                device=self._stage.learner._device,
                name="Intermediate stage metadata",
            )

    def forward_single_eval(self, *args, **kwargs):
        """
        Forward evaluate an input without training

        Args:
            *args: input arguments
            **kwargs: keyword input arguments
        """
        self._calculate_eval_comm_tensors(*args, _single=True, **kwargs)

        # First stage logic
        if self._stage.stage_nr == 0:
            res = self._stage.forward_eval(*args, org_args=args, **kwargs)
            # Send to next stage
            res = self.post_process_forward_eval_before_send(res)
            send_tensor(tensor=res, dst=1, name="First stage", debug=False)
            return res

        # Last stage logic
        elif self._stage.stage_nr == self._stage.total_stages - 1:
            # Rcv output from previous stage
            _in = recv_tensor(
                self._eval_input_size,
                dtype=self._eval_input_dtype,
                src=self._stage.stage_nr - 1,
                device=self._stage.learner._device,
                name="Last stage",
                debug=False,
            )
            res = self._stage.forward_eval(_in, org_args=args, **kwargs)
            return res

        # Intermediate stages logic
        else:
            _in = recv_tensor(
                self._eval_input_size,
                dtype=self._eval_input_dtype,
                src=self._stage.stage_nr - 1,
                device=self._stage.learner._device,
                name="Intermediate stage",
                debug=False,
            )

            res = self._stage.forward_eval(_in, org_args=args, **kwargs)
            res = self.post_process_forward_eval_before_send(res)

            send_tensor(res, dst=self._stage.stage_nr + 1, name="Intermediate stage")
            return res

    def forward_eval(
        self,
        dataloader: DataLoader,
        read_batch_fn: Optional[ReadBatchFnType] = None,
    ):
        """
        Forward evaluate an input without training

        Args:
            dataloader (DataLoader): Data loader
            read_batch_fn (Optional(Function)): Utility function to parse dataloader sample into proper input for model
        """
        self._init_eval(dataloader, read_batch_fn)
        batch = next(iter(self._eval_dataloader))
        args, kwargs, target = self._eval_read_batch_fn(
            batch, device=self._stage.learner._device
        )
        self._calculate_eval_comm_tensors(
            *args, _single=False, _target=target, **kwargs
        )

        res_list: List[torch.Tensor] = []
        loss_list: List[torch.Tensor] = []

        # First stage logic
        if self._stage.stage_nr == 0:
            for i, batch in enumerate(self._eval_dataloader):
                args, kwargs, target = self._eval_read_batch_fn(
                    batch, device=self._stage.learner._device
                )
                org_res = self._stage.forward_eval(*args, org_args=args, **kwargs)
                loss = self._stage.get_loss(
                    self.post_process_forward_eval_before_loss(org_res),
                    target=target,
                    org_args=args,
                    epoch=0,
                    batch_nr=i,
                    **kwargs,
                )
                # Send to next stage
                res = self.post_process_forward_eval_before_send(org_res)
                send_tensor(tensor=res, dst=1, name="First stage", debug=False)
                send_tensor(tensor=target, dst=1, name="First stage", debug=False)
                res_list.append(org_res)
                loss_list.append(loss)

        # Last stage logic
        elif self._stage.stage_nr == self._stage.total_stages - 1:
            for i in range(self._eval_number_of_batches):
                # Rcv output from previous stage
                _in = recv_tensor(
                    size=(
                        self._get_eval_batch_size(batch_nr=i),
                        *self._eval_input_size,
                    ),
                    dtype=self._eval_input_dtype,
                    src=self._stage.stage_nr - 1,
                    device=self._stage.learner._device,
                    name="Last stage",
                    debug=False,
                )
                target = recv_tensor(
                    size=(
                        self._get_eval_batch_size(batch_nr=i),
                        *self._eval_target_size,
                    ),
                    dtype=self._eval_target_dtype,
                    src=self._stage.stage_nr - 1,
                    device=self._stage.learner._device,
                    name="Last stage",
                    debug=False,
                )
                res = self._stage.forward_eval(_in, org_args=())
                loss = self._stage.get_loss(
                    self.post_process_forward_eval_before_loss(res),
                    target=target,
                    org_args=(),
                    epoch=0,
                    batch_nr=i,
                )
                res_list.append(res)
                loss_list.append(loss)

                if (
                    self._benchmark_config.enabled
                    and self._benchmark_config.test_per_epoch
                ):
                    correct = Benchmark().get_saved_value("correct")
                    correct += self._benchmark_config.get_correct(res, target)
                    Benchmark().save_value(name="correct", value=correct)

        # Intermediate stages logic
        else:
            for i in range(self._eval_number_of_batches):
                _in = recv_tensor(
                    size=(
                        self._get_eval_batch_size(batch_nr=i),
                        *self._eval_input_size,
                    ),
                    dtype=self._eval_input_dtype,
                    src=self._stage.stage_nr - 1,
                    device=self._stage.learner._device,
                    name="Intermediate stage",
                    debug=False,
                )
                target = recv_tensor(
                    size=(
                        self._get_eval_batch_size(batch_nr=i),
                        *self._eval_target_size,
                    ),
                    dtype=self._eval_target_dtype,
                    src=self._stage.stage_nr - 1,
                    device=self._stage.learner._device,
                    name="Intermediate stage",
                    debug=False,
                )

                org_res = self._stage.forward_eval(_in, org_args=())
                loss = self._stage.get_loss(
                    self.post_process_forward_eval_before_loss(org_res),
                    target=target,
                    org_args=(),
                    epoch=0,
                    batch_nr=i,
                )
                res = self.post_process_forward_eval_before_send(org_res)

                send_tensor(
                    res, dst=self._stage.stage_nr + 1, name="Intermediate stage"
                )
                send_tensor(
                    target, dst=self._stage.stage_nr + 1, name="Intermediate stage"
                )
                res_list.append(org_res)
                loss_list.append(loss)

        return res_list, loss_list

    def _should_benchmark_details(self) -> bool:
        return (
            self._benchmark_config.enabled and self._benchmark_config.benchmark_details
        )

    def _do_grad_step(self, end_res: torch.Tensor, epoch: int, batch_nr: int):
        """
        Do a gradient step for the end result of batch number.
        Batch number should be of the end_res tensor and not for the running res tensor!

        Args:
            end_res (torch.Tensor): The end result of a pipeline run
            batch_nr (int): The batch number the end_res tensor is for
        """
        # Load correct model params
        self._stage.set_additional_params(
            self._model_extra_params[batch_nr % self._stage.total_stages]
        )
        # Update grads
        self._stage.step(end_res, epoch, batch_nr)

    def _save_additional_params(self, batch_nr: int):
        """
        Save the additional model parameters for the later grad step

        Args:
            batch_nr (int): The batch number for which do save the model params for the delayed grad step
        """
        self._model_extra_params[batch_nr % self._stage.total_stages] = (
            self._stage.get_additional_params()
        )

    def _get_eval_batch_size(self, batch_nr: int) -> int:
        """
        Get the batch size for the specific batch number. The last batch size might differ
        """
        cur_batch_size = (
            self._eval_batch_size
            if batch_nr != self._eval_number_of_batches - 1
            else self._eval_last_batch_size
        )
        return cur_batch_size

    def _get_train_batch_size(self, batch_nr: int) -> int:
        """
        Get the batch size for the specific batch number. The last batch size might differ
        """
        cur_batch_size = (
            self._train_batch_size
            if batch_nr != self._train_number_of_batches - 1
            else self._train_last_batch_size
        )
        return cur_batch_size

    def _init_eval(
        self,
        dataloader: DataLoader,
        read_batch_fn: Optional[ReadBatchFnType],
    ):
        """
        Inits eval variables
        """
        assert hasattr(dataloader.dataset, "__len__"), "dataset must implement __len__"
        self._eval_number_samples = len(dataloader.dataset)  # type: ignore

        assert dataloader.batch_size != None, "Batch size must not be None"
        self._eval_batch_size = dataloader.batch_size

        self._eval_dataloader = dataloader

        example_batch = next(iter(self._eval_dataloader))
        if not read_batch_fn:
            self._eval_read_batch_fn = self._default_get_train_args
            assert isinstance(
                example_batch[0], torch.Tensor
            ), f"First value of dataloader batch was expected to be torch.Tensor but is {type(example_batch[0])}. Use custom read_batch_fn function to handle custom dataloader results"
            assert isinstance(
                example_batch[1], torch.Tensor
            ), f"Second value of dataloader batch was expected to be torch.Tensor but is {type(example_batch[0])}. Use custom read_batch_fn function to handle custom dataloader results"
        else:
            self._eval_read_batch_fn = read_batch_fn

        # Variables for setting correct batch_size while communicating
        drop_last = self._eval_dataloader.drop_last
        self._eval_last_batch_size = (
            self._eval_batch_size
            if drop_last
            else (self._eval_number_samples % self._eval_batch_size)
        )
        self._eval_number_of_batches: int = (
            self._eval_number_samples + self._eval_batch_size - 1
        ) // self._eval_batch_size

    def _init_train(
        self,
        dataloader: DataLoader,
        read_batch_fn: Optional[ReadBatchFnType],
    ):
        """
        Inits training variables
        """
        assert hasattr(dataloader.dataset, "__len__"), "dataset must implement __len__"
        self._train_number_samples = len(dataloader.dataset)  # type: ignore

        assert dataloader.batch_size != None, "Batch size must not be None"
        self._train_batch_size = dataloader.batch_size

        self._train_dataloader = dataloader

        example_batch = next(iter(self._train_dataloader))
        if not read_batch_fn:
            self._train_read_batch_fn = self._default_get_train_args
            assert isinstance(
                example_batch[0], torch.Tensor
            ), f"First value of dataloader batch was expected to be torch.Tensor but is {type(example_batch[0])}. Use custom read_batch_fn function to handle custom dataloader results"
            assert isinstance(
                example_batch[1], torch.Tensor
            ), f"Second value of dataloader batch was expected to be torch.Tensor but is {type(example_batch[0])}. Use custom read_batch_fn function to handle custom dataloader results"
        else:
            self._train_read_batch_fn = read_batch_fn

        # Variables for setting correct batch_size while communicating
        drop_last = self._train_dataloader.drop_last
        self._train_last_batch_size = (
            self._train_batch_size
            if drop_last
            else (self._train_number_samples % self._train_batch_size)
        )
        self._train_number_of_batches: int = (
            self._train_number_samples + self._train_batch_size - 1
        ) // self._train_batch_size

    def _init_first_stage(self, *args, target, epoch, batch_nr, **kwargs):
        # Do forward pass
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().start_timer_sum(name="calc")
        res = self._stage.forward_train(
            *args,
            org_args=args,
            target=target,
            epoch=epoch,
            batch_nr=batch_nr,
            **kwargs,
        )
        res = self.post_process_forward_train_before_send(res)

        # Save additional model params
        self._save_additional_params(batch_nr)

        # Send to next stage
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().stop_timer_sum(name="calc")
            Benchmark().start_timer_sum(name="Send")
        send_tensor(
            tensor=res,
            dst=1,
            name=f"Init res {batch_nr}",
        )
        send_tensor(
            tensor=target,
            dst=1,
            name=f"Init target {batch_nr}",
        )
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().stop_timer_sum(name="Send")

    def _run_first_stage(self, *args, target, epoch, batch_nr, **kwargs):
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().start_timer_sum(name="Recv")
        end_res = recv_tensor(
            size=self._train_end_res_size,
            dtype=self._train_end_res_dtype,
            src=self._stage.total_stages - 1,
            device=self._stage.learner._device,
            name=f"Run end_res {batch_nr}",
            debug=False,
        )
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().stop_timer_sum(name="Recv")
            Benchmark().start_timer_sum(name="calc")

        # Do grad step
        self._do_grad_step(
            end_res, epoch=epoch, batch_nr=batch_nr - self._stage.total_stages
        )

        # Do forward pass
        res = self._stage.forward_train(
            *args,
            org_args=args,
            target=target,
            epoch=epoch,
            batch_nr=batch_nr,
            **kwargs,
        )
        res = self.post_process_forward_train_before_send(res)

        # Save additional model params
        self._save_additional_params(batch_nr)

        # Send to next stage
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().stop_timer_sum(name="calc")
            Benchmark().start_timer_sum(name="Send")
        send_tensor(
            tensor=end_res,
            dst=1,
            name=f"Run end_res {batch_nr}",
            debug=False,
        )
        send_tensor(
            tensor=res,
            dst=1,
            name=f"Run res {batch_nr}",
            debug=False,
        )
        send_tensor(
            tensor=target,
            dst=1,
            name=f"Run target {batch_nr}",
        )
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().stop_timer_sum(name="Send")

    def _end_first_stage(self, epoch: int):
        for i in range(self._stage.total_stages):
            if self._should_benchmark_details():
                torch.cuda.synchronize()
                Benchmark().start_timer_sum(name="Recv")
            end_res = recv_tensor(
                size=self._train_end_res_size,
                dtype=self._train_end_res_dtype,
                src=self._stage.total_stages - 1,
                device=self._stage.learner._device,
                name=f"End end_res pickup run {i}",
                debug=False,
            )
            if self._should_benchmark_details():
                torch.cuda.synchronize()
                Benchmark().stop_timer_sum(name="Recv")
                Benchmark().start_timer_sum(name="calc")

            # Do grad step
            batch_nr = len(self._train_dataloader) - self._stage.total_stages + i
            self._do_grad_step(end_res, epoch=epoch, batch_nr=batch_nr)

            if self._should_benchmark_details():
                torch.cuda.synchronize()
                Benchmark().stop_timer_sum(name="calc")
                Benchmark().start_timer_sum(name="Send")
            send_tensor(
                tensor=end_res,
                dst=1,
                name=f"End end_res pickup run {i}",
                debug=False,
            )
            if self._should_benchmark_details():
                torch.cuda.synchronize()
                Benchmark().stop_timer_sum(name="Send")

    def _init_intermediate_stage(self, epoch, batch_nr):
        # Rcv output from previous stage
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().start_timer_sum(name="Recv")
        _in = recv_tensor(
            size=(self._get_train_batch_size(batch_nr), *self._train_input_size),
            dtype=self._train_input_dtype,
            src=self._stage.stage_nr - 1,
            device=self._stage.learner._device,
            name=f"Init {batch_nr}",
        )
        target = recv_tensor(
            size=(self._get_train_batch_size(batch_nr), *self._train_target_size),
            dtype=self._train_target_dtype,
            src=self._stage.stage_nr - 1,
            device=self._stage.learner._device,
            name=f"Init {batch_nr}",
        )
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().stop_timer_sum(name="Recv")
            Benchmark().start_timer_sum(name="calc")

        # Forward pass
        res = self._stage.forward_train(
            _in,
            org_args=(),
            target=target,
            epoch=epoch,
            batch_nr=batch_nr,
        )
        res = self.post_process_forward_train_before_send(res)

        # Save additional model params
        self._save_additional_params(batch_nr)

        # Send res to next stage
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().stop_timer_sum(name="calc")
            Benchmark().start_timer_sum(name="Send")
        send_tensor(
            tensor=res,
            dst=self._stage.stage_nr + 1,
            name=f"Init res {batch_nr}",
        )
        send_tensor(
            tensor=target,
            dst=self._stage.stage_nr + 1,
            name=f"Init target {batch_nr}",
        )
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().stop_timer_sum(name="Send")

    def _run_intermediate_stage(self, epoch, batch_nr):
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().start_timer_sum(name="Recv")
        end_res = recv_tensor(
            size=self._train_end_res_size,
            dtype=self._train_end_res_dtype,
            src=self._stage.stage_nr - 1,
            device=self._stage.learner._device,
            name=f"Run end_res {batch_nr}",
            debug=False,
        )
        _in = recv_tensor(
            size=(self._get_train_batch_size(batch_nr), *self._train_input_size),
            dtype=self._train_input_dtype,
            src=self._stage.stage_nr - 1,
            device=self._stage.learner._device,
            name=f"Run res {batch_nr}",
            debug=False,
        )
        target = recv_tensor(
            size=(self._get_train_batch_size(batch_nr), *self._train_target_size),
            dtype=self._train_target_dtype,
            src=self._stage.stage_nr - 1,
            device=self._stage.learner._device,
            name=f"Run target {batch_nr}",
            debug=False,
        )
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().stop_timer_sum(name="Recv")
            Benchmark().start_timer_sum(name="calc")

        # Do grad step
        self._do_grad_step(
            end_res, epoch=epoch, batch_nr=batch_nr - self._stage.total_stages
        )

        # Forward pass
        res = self._stage.forward_train(
            _in,
            org_args=(),
            target=target,
            epoch=epoch,
            batch_nr=batch_nr,
        )
        res = self.post_process_forward_train_before_send(res)

        # Save additional model params
        self._save_additional_params(batch_nr)

        # Send to next stage
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().stop_timer_sum(name="calc")
            Benchmark().start_timer_sum(name="Send")
        send_tensor(
            tensor=end_res,
            dst=self._stage.stage_nr + 1,
            name=f"Run end_res {batch_nr}",
            debug=False,
        )
        send_tensor(
            tensor=res,
            dst=self._stage.stage_nr + 1,
            name=f"Run res {batch_nr}",
            debug=False,
        )
        send_tensor(
            tensor=target,
            dst=self._stage.stage_nr + 1,
            name=f"Run target {batch_nr}",
            debug=False,
        )
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().stop_timer_sum(name="Send")

    def _end_intermediate_stage(self, epoch: int):
        for i in range(self._stage.total_stages):
            if self._should_benchmark_details():
                torch.cuda.synchronize()
                Benchmark().start_timer_sum(name="Recv")
            end_res = recv_tensor(
                size=self._train_end_res_size,
                dtype=self._train_end_res_dtype,
                src=self._stage.stage_nr - 1,
                device=self._stage.learner._device,
                name=f"End end_res pickup run {i}",
                debug=False,
            )
            if self._should_benchmark_details():
                torch.cuda.synchronize()
                Benchmark().stop_timer_sum(name="Recv")
                Benchmark().start_timer_sum(name="calc")

            # Do grad step
            batch_nr = len(self._train_dataloader) - self._stage.total_stages + i
            self._do_grad_step(end_res, epoch=epoch, batch_nr=batch_nr)

            if self._should_benchmark_details():
                torch.cuda.synchronize()
                Benchmark().stop_timer_sum(name="calc")
                Benchmark().start_timer_sum(name="Send")
            send_tensor(
                tensor=end_res,
                dst=self._stage.stage_nr + 1,
                name=f"End end_res pickup run {i}",
                debug=False,
            )
            if self._should_benchmark_details():
                torch.cuda.synchronize()
                Benchmark().stop_timer_sum(name="Send")

    def _init_last_stage(self, epoch, batch_nr):
        # Rcv output from previous stage
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().start_timer_sum(name="Recv")
        _in = recv_tensor(
            size=(self._get_train_batch_size(batch_nr), *self._train_input_size),
            dtype=self._train_input_dtype,
            src=self._stage.stage_nr - 1,
            device=self._stage.learner._device,
            name=f"Init res {batch_nr}",
        )
        target = recv_tensor(
            size=(self._get_train_batch_size(batch_nr), *self._train_target_size),
            dtype=self._train_target_dtype,
            src=self._stage.stage_nr - 1,
            device=self._stage.learner._device,
            name=f"Init target {batch_nr}",
        )
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().stop_timer_sum(name="Recv")
            Benchmark().start_timer_sum(name="calc")

        # Forward pass
        res = self._stage.forward_train(
            _in,
            org_args=(),
            target=target,
            epoch=epoch,
            batch_nr=batch_nr,
        )

        end_res = self._stage.get_loss(
            res,
            org_args=(),
            target=target,
            epoch=epoch,
            batch_nr=batch_nr,
        )

        # Save additional model params
        self._save_additional_params(batch_nr)

        # Send end_res back to first stage
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().stop_timer_sum(name="calc")
        if self._benchmark_config.enabled:
            Benchmark().avg_value(
                name="loss", value=self._benchmark_config.get_loss(end_res)
            )
        if self._should_benchmark_details():
            Benchmark().start_timer_sum(name="Send")
        send_tensor(
            tensor=end_res,
            dst=0,
            name=f"Init end_res {batch_nr}",
        )
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().stop_timer_sum(name="Send")

    def _run_last_stage(self, epoch, batch_nr):
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().start_timer_sum(name="Recv")
        end_res = recv_tensor(
            size=self._train_end_res_size,
            dtype=self._train_end_res_dtype,
            src=self._stage.stage_nr - 1,
            device=self._stage.learner._device,
            name=f"Run end_res {batch_nr}",
            debug=False,
        )
        _in = recv_tensor(
            size=(self._get_train_batch_size(batch_nr), *self._train_input_size),
            dtype=self._train_input_dtype,
            src=self._stage.stage_nr - 1,
            device=self._stage.learner._device,
            name=f"Run res {batch_nr}",
            debug=False,
        )
        target = recv_tensor(
            size=(self._get_train_batch_size(batch_nr), *self._train_target_size),
            dtype=self._train_target_dtype,
            src=self._stage.stage_nr - 1,
            device=self._stage.learner._device,
            name=f"Run target {batch_nr}",
            debug=False,
        )
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().stop_timer_sum(name="Recv")
            Benchmark().start_timer_sum(name="calc")

        # Do grad step
        self._do_grad_step(
            end_res, epoch=epoch, batch_nr=batch_nr - self._stage.total_stages
        )

        # Forward pass
        res = self._stage.forward_train(
            _in,
            org_args=(),
            target=target,
            epoch=epoch,
            batch_nr=batch_nr,
        )

        if self._should_benchmark_details():
            torch.cuda.synchronize()

        end_res = self._stage.get_loss(
            res,
            target=target,
            org_args=(),
            epoch=epoch,
            batch_nr=batch_nr,
        )

        # Save additional model params
        self._save_additional_params(batch_nr)

        # Send end_res back to first stage
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().stop_timer_sum(name="calc")
        if self._benchmark_config.enabled:
            Benchmark().avg_value(
                name="loss", value=self._benchmark_config.get_loss(end_res)
            )
        if self._should_benchmark_details():
            Benchmark().start_timer_sum(name="Send")
        send_tensor(
            tensor=end_res,
            dst=0,
            name=f"Run end_res {batch_nr}",
            debug=False,
        )
        if self._should_benchmark_details():
            torch.cuda.synchronize()
            Benchmark().stop_timer_sum(name="Send")

    def _end_last_stage(self, epoch: int):
        for i in range(self._stage.total_stages):
            if self._should_benchmark_details():
                torch.cuda.synchronize()
                Benchmark().start_timer_sum(name="Recv")
            end_res = recv_tensor(
                size=self._train_end_res_size,
                dtype=self._train_end_res_dtype,
                src=self._stage.stage_nr - 1,
                device=self._stage.learner._device,
                name=f"End end_res pickup run {i}",
                debug=False,
            )
            if self._should_benchmark_details():
                torch.cuda.synchronize()
                Benchmark().stop_timer_sum(name="Recv")
                Benchmark().start_timer_sum(name="calc")

            # Do grad step
            batch_nr = len(self._train_dataloader) - self._stage.total_stages + i
            self._do_grad_step(end_res, epoch=epoch, batch_nr=batch_nr)
            if self._should_benchmark_details():
                torch.cuda.synchronize()
                Benchmark().start_timer_sum(name="calc")

    @staticmethod
    def _default_get_train_args(
        batch: Tuple, device: torch.device
    ) -> Tuple[Tuple, Dict, Any]:
        x = batch[0].to(device)
        y = batch[1].to(device)
        return ((x,), {}, y)

    def train(
        self,
        dataloader: DataLoader,
        epochs: int,
        save_every: int = -1,
        read_batch_fn: Optional[ReadBatchFnType] = None,
        benchmark_config: BenchmarkConfig = BenchmarkConfig(enabled=False),
    ):
        """
        Trains the model for number of epochs

        Args:
            dataloader (DataLoader): Dataloader
            epochs (int): Number of epochs to run
            save_every (int): Save every n-th epoch
            read_batch_fn (Optional(Function)): Utility function to parse dataloader sample into proper input for model
            benchmark_config (BenchmarkConfig): Configuration whether to run benchmarks

        Example:
            train_data = ...
            scheduler = PipelineScheduler(...)

            dataloader = DataLoader(
                train_data, batch_size=64
            )

            scheduler.train(dataloader=dataloader, epochs=40, save_every=2)
        """
        # Init
        self._benchmark_config = benchmark_config
        if self._benchmark_config.enabled:
            Benchmark().start_timer("init")
        self._init_train(dataloader, read_batch_fn)
        self._calculate_train_comm_tensors()
        if self._benchmark_config.enabled:
            init_time = Benchmark().end_timer("init")
            Benchmark().save_line(name=f"global_time", value=f"init, {init_time}")

        # Run pipeline
        e = self._stage.load_checkpoint()
        save_checkpoint = save_every

        while e < epochs:
            if self._benchmark_config.enabled:
                Benchmark().start_timer("epoch")
                if self._benchmark_config.benchmark_mem:
                    Benchmark().reset_device_peak_mem()
            # First stage logic --------------------------------------------------------------------
            if self._stage.stage_nr == 0:
                print(f"Starting epoch {e}")
                if self._should_benchmark_details:
                    Benchmark().start_timer(name="outer_loop")
                for i, batch in enumerate(self._train_dataloader):
                    args, kwargs, target = self._train_read_batch_fn(
                        batch, device=self._stage.learner._device
                    )

                    if self._should_benchmark_details:
                        Benchmark().start_timer_sum(name="inner_loop")

                    # Init pipeline
                    if i < self._stage.total_stages:
                        self._init_first_stage(
                            *args, target=target, epoch=e, batch_nr=i, **kwargs
                        )

                    # Rcv res and start next run
                    else:
                        self._run_first_stage(
                            *args, target=target, epoch=e, batch_nr=i, **kwargs
                        )

                    if self._should_benchmark_details:
                        Benchmark().stop_timer_sum(name="inner_loop")

                if self._should_benchmark_details:
                    outer_loop_time = Benchmark().end_timer(name="outer_loop")
                    dataloader_time = outer_loop_time - Benchmark().get_total_time(
                        name="inner_loop"
                    )
                    Benchmark().reset_total_time(name="inner_loop")
                    Benchmark().save_value(
                        name="dataloader_time", value=dataloader_time
                    )
                # Rcv last res and end
                self._end_first_stage(epoch=e)

            # Last stage logic ---------------------------------------------------------------------
            elif self._stage.stage_nr == self._stage.total_stages - 1:
                if self._should_benchmark_details:
                    Benchmark().start_timer(name="outer_loop")
                for i in range(self._train_number_of_batches):
                    if self._should_benchmark_details:
                        Benchmark().start_timer_sum(name="inner_loop")

                    # Init pipeline
                    if i < self._stage.total_stages:
                        self._init_last_stage(epoch=e, batch_nr=i)

                    # Rcv res and start next run
                    else:
                        self._run_last_stage(epoch=e, batch_nr=i)

                    if self._should_benchmark_details:
                        Benchmark().stop_timer_sum(name="inner_loop")

                if self._should_benchmark_details:
                    outer_loop_time = Benchmark().end_timer(name="outer_loop")
                    dataloader_time = outer_loop_time - Benchmark().get_total_time(
                        name="inner_loop"
                    )
                    Benchmark().reset_total_time(name="inner_loop")
                    Benchmark().save_value(
                        name="dataloader_time", value=dataloader_time
                    )

                # Rcv last res and end
                self._end_last_stage(epoch=e)
                print(f"Ended epoch {e}")

            # Intermediate stages logic ------------------------------------------------------------
            else:
                if self._should_benchmark_details:
                    Benchmark().start_timer(name="outer_loop")
                for i in range(self._train_number_of_batches):
                    if self._should_benchmark_details:
                        Benchmark().start_timer_sum(name="inner_loop")
                    # Init pipeline
                    if i < self._stage.total_stages:
                        self._init_intermediate_stage(epoch=e, batch_nr=i)

                    # Rcv res and start next run
                    else:
                        self._run_intermediate_stage(epoch=e, batch_nr=i)

                    if self._should_benchmark_details:
                        Benchmark().stop_timer_sum(name="inner_loop")

                if self._should_benchmark_details:
                    outer_loop_time = Benchmark().end_timer(name="outer_loop")
                    dataloader_time = outer_loop_time - Benchmark().get_total_time(
                        name="inner_loop"
                    )
                    Benchmark().reset_total_time(name="inner_loop")
                    Benchmark().save_value(
                        name="dataloader_time", value=dataloader_time
                    )

                # Rcv last res and end
                self._end_intermediate_stage(epoch=e)

            if self._benchmark_config.enabled:
                epoch_time = Benchmark().end_timer("epoch")

                if self._benchmark_config.benchmark_mem:
                    peak_mem_bytes = Benchmark().get_device_peak_mem()
                    Benchmark().save_line(
                        name=f"peak_mem_bytes",
                        value=f"{e}, {peak_mem_bytes}",
                    )

                Benchmark().save_line(
                    name=f"global_time",
                    value=f"{e}, {epoch_time}",
                )

                if benchmark_config.benchmark_details:
                    send_time = Benchmark().get_total_time("Send")
                    Benchmark().reset_total_time("Send")

                    recv_time = Benchmark().get_total_time("Recv")
                    Benchmark().reset_total_time("Recv")

                    calc_time = Benchmark().get_total_time("calc")
                    Benchmark().reset_total_time("calc")

                    dataloader_time = Benchmark().get_saved_value(
                        name="dataloader_time"
                    )

                    Benchmark().save_line(
                        name=f"details",
                        value=f"{e}, {send_time}, {recv_time}, {calc_time}, {dataloader_time}",
                    )

                if self._stage.stage_nr == self._stage.total_stages - 1:
                    avg_train_loss = Benchmark().get_avg_value(name="loss")
                    Benchmark().reset_avg_value(name="loss")
                    Benchmark().save_line(
                        name=f"train_loss",
                        value=f"{e}, {avg_train_loss}",
                    )

                if self._benchmark_config.test_per_epoch:
                    assert (
                        self._benchmark_config.test_dataloader != None
                    ), "benchmark_config.test_per_epoch is True but no dataloader was given in benchmark_config.test_dataloader"
                    res_list, loss_list = self.forward_eval(
                        dataloader=self._benchmark_config.test_dataloader,
                        read_batch_fn=read_batch_fn,
                    )

                    if self._stage.stage_nr == self._stage.total_stages - 1:
                        parsed_numbers = [
                            self._benchmark_config.get_loss(x) for x in loss_list
                        ]
                        avg_test_loss = sum(parsed_numbers) / len(parsed_numbers)
                        correct = Benchmark().get_saved_value(name="correct")
                        correct = correct / self._eval_number_samples
                        Benchmark().save_value(name="correct", value=0)
                        Benchmark().save_line(
                            name=f"test_loss",
                            value=f"{e}, {avg_test_loss}, {correct}",
                        )

                Benchmark().flush(
                    filename=f"{self._benchmark_config.output_file_name}{self._stage.stage_nr}"
                )

            save_checkpoint = save_checkpoint - 1
            if save_checkpoint == 0:
                self._stage.save_checkpoint(e)
                save_checkpoint = save_every

            e = e + 1
