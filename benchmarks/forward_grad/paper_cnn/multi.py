import argparse
import os
import numpy as np
import torch
from torch import nn, optim
import torchvision
import torchvision.transforms as transforms
import torch.distributed as dist
from torch.distributed import init_process_group, destroy_process_group
from torch.distributed.pipelining import pipeline, SplitPoint

from pipeforward.benchmark.benchmark_config import BenchmarkConfig
from pipeforward.benchmark.forward_grad_multi_bench import ForwardGradMultiBench
from pipeforward.benchmark.paper_cnn_model import CNN
from pipeforward.learner.forward_gradient.learner import ForwardGradLearner

split_configs = [
    {
        "conv3": SplitPoint.BEGINNING
    },
    {
        "conv2": SplitPoint.BEGINNING,
        "conv4": SplitPoint.BEGINNING,
    },
    {
        "conv2": SplitPoint.BEGINNING,
        "conv3": SplitPoint.BEGINNING,
        "fc1": SplitPoint.BEGINNING,
    },
]


def parse_args():
    parser = argparse.ArgumentParser(description="Forward Gradient Benchmark with configurable LR and Scheduler")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate for optimizer")
    parser.add_argument("--scheduler", type=float, default=3e-5, help="Scheduler decay rate")
    args = parser.parse_args()
    print("=== Training Configuration ===")
    for k, v in vars(args).items():
        print(f"{k.upper():>12}: {v}")
    print("==============================")
    return args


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

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
    )

    # Define the batch size
    batch_size = 64

    # Create train and test dataset...
    train_dataset = torchvision.datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root="./data", train=False, download=True, transform=transform
    )

    loss_fn = nn.CrossEntropyLoss()

    def create_optimizer(model):
        return torch.optim.SGD(model.parameters(), lr=LR)

    def lr_lambda(global_step):
        return np.exp(-global_step * SCHEDULER)

    def create_scheduler(optimizer: optim.Optimizer):
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    def scheduler_step(epoch: int, batch_nr: int):
        return True

    learner = ForwardGradLearner(
        loss_fn=loss_fn,
        optimizer_fn=create_optimizer,
        device=device,
        scheduler_fn=create_scheduler,
        scheduler_step=scheduler_step,
    )

    train_dataloader = torch.utils.data.DataLoader(
        dataset=train_dataset, batch_size=batch_size, shuffle=True, num_workers=4
    )
    test_dataloader = torch.utils.data.DataLoader(
        dataset=test_dataset, batch_size=batch_size, shuffle=False, num_workers=4
    )

    multiBenchmarker = ForwardGradMultiBench(
        model=CNN(),
        split_spec=split_configs[dist.get_world_size() - 2],
        forward_learner=learner,
        train_dataloader=train_dataloader,
    )

    multiBenchmarker.runAccuracy(
        test_dataloader=test_dataloader, epochs=150, filename=f"acc_cnn_benchmarks{dist.get_world_size()}/benchmark"
    )
    # multiBenchmarker.runDetailed(filename="detailed_fnn_benchmarks{dist.get_world_size()}/benchmarks")

    print(f"[{dist.get_rank()}]: Done")

    destroy_process_group()


if __name__ == "__main__":
    main()
