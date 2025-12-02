import argparse
import os
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import torch.distributed as dist
from torch.distributed import init_process_group, destroy_process_group
from torch.distributed.pipelining import pipeline, SplitPoint

from pipeforward.benchmark.benchmark_config import BenchmarkConfig
from pipeforward.benchmark.forward_grad_multi_bench import ForwardGradMultiBench
from pipeforward.learner.forward_gradient.learner import ForwardGradLearner

split_configs = [
    {
        "layer3.12": SplitPoint.BEGINNING,
    },
    {
        "layer3.5": SplitPoint.BEGINNING,
        "layer3.22": SplitPoint.BEGINNING,
    },
    {
        "layer3": SplitPoint.BEGINNING,
        "layer3.13": SplitPoint.BEGINNING,
        "layer3.26": SplitPoint.BEGINNING,
    },
]


def parse_args():
    parser = argparse.ArgumentParser(description="Forward Gradient Benchmark with configurable LR and Scheduler")
    parser.add_argument("--detailed", action="store_true", help="Run detailed mode")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate for optimizer")
    parser.add_argument("--scheduler", type=float, default=8e-5, help="Scheduler decay rate")
    return parser.parse_args()


def parallel_setup():
    rank = int(os.getenv("SLURM_PROCID") or 0)
    world_size = int(os.getenv("SLURM_NTASKS") or 1)

    torch.cuda.set_device(rank)
    init_process_group(backend="nccl", rank=rank, world_size=world_size)

    print(f"Rank {dist.get_rank()} sees devices: {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print(f"Rank {dist.get_rank()} current device: {torch.cuda.current_device()}")



def main():
    if not torch.cuda.is_available():
        raise RuntimeError
    parallel_setup()
    device = torch.device("cuda")
    print(f"Using {device} device")

    args = parse_args()
    LR = args.lr
    SCHEDULER = args.scheduler
    DETAILED = args.detailed

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x.repeat(3, 1, 1)),  # grayscale to 3 channels
        ]
    )

    train_data = datasets.FashionMNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform,
    )

    test_data = datasets.FashionMNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform,
    )

    batch_size = 64

    loss_fn = nn.CrossEntropyLoss()

    def create_optimizer(model):
        return torch.optim.Adam(model.parameters(), lr=LR)


    learner = ForwardGradLearner(
        loss_fn=loss_fn,
        optimizer_fn=create_optimizer,
        device=device,
    )

    train_dataloader = torch.utils.data.DataLoader(
        dataset=train_data, batch_size=batch_size, shuffle=True, num_workers=2
    )
    test_dataloader = torch.utils.data.DataLoader(
        dataset=test_data, batch_size=batch_size, shuffle=False, num_workers=2
    )

    model = models.resnet152(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)

    multiBenchmarker = ForwardGradMultiBench(
        model=model,
        split_spec=split_configs[dist.get_world_size() - 2],
        forward_learner=learner,
        train_dataloader=train_dataloader,
    )

    # multiBenchmarker.runAccuracy(
    #     test_dataloader=test_dataloader, epochs=10, filename=f"acc_resnet152_benchmarks{dist.get_world_size()}/benchmark"
    # )
    if DETAILED:
        multiBenchmarker.runDetailed(filename=f"detailed_resnet152_benchmarks{dist.get_world_size()}/benchmarks")
    else:
        multiBenchmarker.runAccuracy(
            test_dataloader=test_dataloader, epochs=50, filename=f"acc_resnet152_benchmarks{dist.get_world_size()}/benchmark"
        )

    print(f"[{dist.get_rank()}]: Done")

    destroy_process_group()


if __name__ == "__main__":
    main()
