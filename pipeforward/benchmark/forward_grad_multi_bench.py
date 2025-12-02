import torch
from torch.utils.data import DataLoader
from pipeforward.benchmark.benchmark_config import BenchmarkConfig
from torch.distributed.pipelining import SplitPoint, pipeline

from pipeforward.learner.forward_gradient.learner import ForwardGradLearner
from pipeforward.learner.forward_gradient.pipeline import (
    ForwardPipelineStage,
    ForwardScheduler,
)


def printModelWithSplit(
    model: torch.nn.Module,
    example_input: torch.Tensor,
    split_spec: dict[str, SplitPoint],
    should_split: bool = False,
):
    print(model)
    print("\n-------------------------------------\n")

    pipe = pipeline(model, mb_args=(example_input,), split_spec=split_spec)

    for i in range(pipe.num_stages):
        split_model = pipe.get_stage_module(i)
        print(split_model)
        print("\n-------------------------------------\n")


def get_loss_fn(loss: torch.Tensor):
    return loss[0].item()


def get_correct(pred: torch.Tensor, target: torch.Tensor) -> int:
    return int((pred.argmax(1) == target).type(torch.float).sum().item())


class ForwardGradMultiBench:
    def __init__(
        self,
        model: torch.nn.Module,
        split_spec: dict[str, SplitPoint],
        forward_learner: ForwardGradLearner,
        train_dataloader: DataLoader,
    ):
        self._train_dataloader = train_dataloader
        example_input, target = next(iter(self._train_dataloader))
        pipe = pipeline(model, mb_args=(example_input,), split_spec=split_spec)
        stages = ForwardPipelineStage.create_stages_from_pipe(pipe, forward_learner)
        self.scheduler = ForwardScheduler(stages=stages)

        self.get_loss_fn = get_loss_fn
        self.get_correct = get_correct

    def runAccuracy(self, test_dataloader: DataLoader, epochs=10, filename="benchmark"):
        benchmark_config = BenchmarkConfig(
            enabled=True,
            get_loss=self.get_loss_fn,
            test_per_epoch=True,
            test_dataloader=test_dataloader,
            benchmark_mem=True,
            benchmark_details=False,
            get_correct=self.get_correct,
            output_file_name=filename,
        )
        self.scheduler.train(
            epochs=epochs,
            dataloader=self._train_dataloader,
            benchmark_config=benchmark_config,
        )

    def runDetailed(self, filename="benchmark"):
        benchmark_config = BenchmarkConfig(
            enabled=True,
            get_loss=self.get_loss_fn,
            test_per_epoch=False,
            benchmark_mem=True,
            benchmark_details=True,
            get_correct=self.get_correct,
            output_file_name=filename,
        )
        self.scheduler.train(
            epochs=5,
            dataloader=self._train_dataloader,
            benchmark_config=benchmark_config,
        )
