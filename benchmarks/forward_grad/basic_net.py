from typing import Dict, Mapping
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
from torch.distributed import init_process_group, destroy_process_group
from torch.distributed.pipelining import pipeline, SplitPoint
import os

from pipeforward.benchmark.benchmark_config import BenchmarkConfig
from pipeforward.learner.forward_gradient import (
    ForwardGradLearner,
    ForwardPipelineStage,
    ForwardScheduler,
)


class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.stage1 = nn.Sequential(
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
        )
        self.stage2 = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
        )
        self.stage3 = nn.Linear(512, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return x


def parallel_setup():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    init_process_group(backend="nccl")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError
    parallel_setup()
    device = torch.device("cuda")
    print(f"Using {device} device")

    # Download training data from open datasets.
    training_data = datasets.FashionMNIST(
        root="./data",
        train=True,
        download=True,
        transform=ToTensor(),
    )

    # Download test data from open datasets.
    test_data = datasets.FashionMNIST(
        root="./data",
        train=False,
        download=True,
        transform=ToTensor(),
    )

    def default_tangent_generator(
        params: Mapping[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        return {name: torch.randn_like(p) for name, p in params.items()}

    # Instantiate the model and prepare input
    loss_fn = nn.CrossEntropyLoss()

    def create_optimizer(model):
        return torch.optim.SGD(model.parameters(), lr=0.05)

    learner = ForwardGradLearner(
        loss_fn=loss_fn,
        optimizer_fn=create_optimizer,
        device=device,
        grad_clipping=5.0,
        tangent_generator=default_tangent_generator,
    )

    # Define pipe
    model = NeuralNetwork()
    split_spec = {
        "stage1": SplitPoint.END,
        "stage2": SplitPoint.END,
    }
    batch_size = 64
    example_input = torch.randn(batch_size, 28, 28)
    pipe = pipeline(model, mb_args=(example_input,), split_spec=split_spec)
    stages = ForwardPipelineStage.create_stages_from_pipe(pipe, learner)

    scheduler = ForwardScheduler(stages=stages)

    g = torch.Generator()
    g.manual_seed(42)

    # Create data loaders.
    train_dataloader = DataLoader(
        training_data, batch_size=batch_size, shuffle=True, generator=g, num_workers=2
    )
    test_dataloader = DataLoader(
        test_data, batch_size=batch_size, shuffle=True, generator=g, num_workers=2
    )

    def get_loss_fn(loss: torch.Tensor):
        return loss[0].item()
    
    def get_correct(pred: torch.Tensor, target: torch.Tensor) -> int:
        return int((pred.argmax(1) == target).type(torch.float).sum().item())

    benchmark_config = BenchmarkConfig(
        enabled=True,
        get_loss=get_loss_fn,
        test_per_epoch=True,
        test_dataloader=test_dataloader,
        benchmark_mem=True,
        benchmark_details=True,
        get_correct=get_correct,
    )

    scheduler.train(
        dataloader=train_dataloader,
        epochs=4,
        save_every=-1,
        benchmark_config=benchmark_config,
    )

    print(f"[{dist.get_rank()}]: Done")

    destroy_process_group()


if __name__ == "__main__":
    main()
