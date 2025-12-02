import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from pipeforward.benchmark.benchmark_config import BenchmarkConfig
from pipeforward.benchmark.benchmark_manager import Benchmark
from pipeforward.learner.forward_gradient.learner import ForwardGradLearner


class ForwardSingleTrainer:
    """
    Utility Trainer that implements training for Forward Gradient and automatically saves
    relevant benchmarks
    """

    def __init__(
        self,
        model: nn.Module,
        learner: ForwardGradLearner,
        train_dataloader,
        device: torch.device,
        benchmark_config: BenchmarkConfig = BenchmarkConfig(enabled=False),
    ):
        self._learner = learner
        self._learner.set_model(model)
        self._train_dataloader = train_dataloader
        self._device = device
        self._benchmark_config = benchmark_config
    
    def _should_benchmark_details(self) -> bool:
        return (
            self._benchmark_config.enabled and self._benchmark_config.benchmark_details
        )

    def train_one_epoch(self, epoch: int):
        if self._should_benchmark_details:
            Benchmark().start_timer(name="outer_loop")
        for batch, (X, y) in enumerate(self._train_dataloader):
            X, y = X.to(self._device), y.to(self._device)
            if self._should_benchmark_details:
                torch.cuda.synchronize()
                Benchmark().start_timer_sum(name="inner_loop")
                Benchmark().start_timer_sum(name="calc")
                Benchmark().start_timer_sum(name="forward_train")

            out = self._learner.forward_train(X)

            if self._should_benchmark_details:
                torch.cuda.synchronize()
                Benchmark().stop_timer_sum(name="forward_train")
                Benchmark().start_timer_sum(name="get_loss")

            loss_dual = self._learner.get_loss(out, y)

            if self._should_benchmark_details:
                torch.cuda.synchronize()
                Benchmark().stop_timer_sum(name="get_loss")
                Benchmark().start_timer_sum(name="step")

            self._learner.step(loss_dual, epoch=epoch, batch_nr=batch)

            if self._should_benchmark_details:
                torch.cuda.synchronize()
                Benchmark().stop_timer_sum(name="step")
                Benchmark().stop_timer_sum(name="calc")

            if self._benchmark_config.enabled:
                Benchmark().avg_value(
                    name="loss", value=self._benchmark_config.get_loss(loss_dual)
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
        

    def test(self, epoch: int, test_dataloader: DataLoader):
        size = len(test_dataloader.dataset)  # type: ignore
        self._learner.model.eval()

        correct = 0
        with torch.no_grad():
            for X, y in test_dataloader:
                X, y = X.to(self._device), y.to(self._device)
                pred = self._learner.forward_train(X)
                test_loss = self._learner.get_loss(pred, y)
                test_loss = test_loss[..., 0].item()
                Benchmark().avg_value(name="test_losses", value=test_loss)
                # test_loss is currently primal and dual
                correct += self._benchmark_config.get_correct(pred, y)
                # correct += (pred[..., 0].argmax(1) == y).type(torch.float).sum().item()

        # test_loss /= num_batches
        correct /= size
        avg_test_loss = Benchmark().get_avg_value(name="test_losses")
        Benchmark().reset_avg_value(name="test_losses")
        Benchmark().save_line(
            name="test_loss", value=f"{epoch}, {avg_test_loss}, {correct}"
        )

    def train(self, epochs: int):
        for e in range(epochs):
            print(f"Epoch {e+1}")
            if self._benchmark_config.enabled:
                Benchmark().start_timer("epoch")
                if self._benchmark_config.benchmark_mem:
                    Benchmark().reset_device_peak_mem()

            self.train_one_epoch(epoch=e)

            if self._benchmark_config.enabled:
                epoch_time = Benchmark().end_timer("epoch")

                if self._benchmark_config.benchmark_mem:
                    peak_mem_bytes = Benchmark().get_device_peak_mem()
                    Benchmark().reset_device_peak_mem()
                    Benchmark().save_line(
                        name=f"peak_mem_bytes",
                        value=f"{e}, {peak_mem_bytes}",
                    )

                Benchmark().save_line(
                    name=f"global_time",
                    value=f"{e}, {epoch_time}",
                )

                avg_train_loss = Benchmark().get_avg_value(name="loss")
                Benchmark().reset_avg_value(name="loss")
                Benchmark().save_line(
                    name=f"train_loss",
                    value=f"{e}, {avg_train_loss}",
                )

                if self._should_benchmark_details():
                    calc_time = Benchmark().get_total_time("calc")
                    Benchmark().reset_total_time("calc")

                    forward_train_time = Benchmark().get_total_time("forward_train")
                    Benchmark().reset_total_time("forward_train")

                    get_loss_time = Benchmark().get_total_time("get_loss")
                    Benchmark().reset_total_time("get_loss")

                    step_time = Benchmark().get_total_time("step")
                    Benchmark().reset_total_time("step")

                    dataloader_time = Benchmark().get_saved_value(
                        name="dataloader_time"
                    )

                    Benchmark().save_line(
                        name=f"details",
                        value=f"{e}, {calc_time}, {dataloader_time}, {forward_train_time}, {get_loss_time}, {step_time}",
                    )

            if self._benchmark_config.test_per_epoch:
                assert (
                    self._benchmark_config.test_dataloader != None
                ), "benchmark_config.test_per_epoch is True but no dataloader was given in benchmark_config.test_dataloader"

                self.test(e, self._benchmark_config.test_dataloader)

            Benchmark().flush(filename=f"{self._benchmark_config.output_file_name}")
