import argparse
import os
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as tf
from torchvision import models
import torch.distributed as dist
from torch.distributed import init_process_group, destroy_process_group
from torch.distributed.pipelining import pipeline, SplitPoint

from pipeforward.benchmark.benchmark_config import BenchmarkConfig
from pipeforward.benchmark.forward_grad_multi_bench import ForwardGradMultiBench
from pipeforward.learner.forward_gradient.learner import ForwardGradLearner

split_configs = [
    {
        "layer2.1": SplitPoint.BEGINNING,
    },
    {
        "layer2": SplitPoint.BEGINNING,
        "layer3.1": SplitPoint.BEGINNING,
    },
    {
        "layer1.1": SplitPoint.BEGINNING,
        "layer2.1": SplitPoint.BEGINNING,
        "layer3.1": SplitPoint.BEGINNING,
    },
]

def parse_args():
    parser = argparse.ArgumentParser(description="Forward Gradient Benchmark with configurable LR and Scheduler")
    parser.add_argument("--detailed", action="store_true", help="Run detailed mode")
    parser.add_argument("--lr", type=float, default=5e-2, help="Learning rate for optimizer")
    parser.add_argument("--momentum", type=float, default=5e-4, help="Momentum for optimizer")
    parser.add_argument("--wd", type=float, default=0.9, help="Weight decay for optimizer")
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
    WD = args.wd
    MOMENTUM = args.momentum
    DETAILED = args.detailed

    transform_train = tf.Compose([
        tf.RandomCrop(32, padding=4),
        tf.RandomHorizontalFlip(),
        tf.ToTensor(),
        tf.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010), inplace=True),
    ])

    transform_test = tf.Compose([
        tf.ToTensor(),
        tf.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010), inplace=True),
    ])

    # Define the batch size
    batch_size = 64

    # Create train and test dataset...
    train_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform_train
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform_test
    )

    batch_size=64

    loss_fn = nn.CrossEntropyLoss()

    def create_optimizer(model):
        return torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WD)


    learner = ForwardGradLearner(
        loss_fn=loss_fn,
        optimizer_fn=create_optimizer,
        device=device,
    )

    train_dataloader = torch.utils.data.DataLoader(
        dataset=train_dataset, batch_size=batch_size, shuffle=True, num_workers=2
    )
    test_dataloader = torch.utils.data.DataLoader(
        dataset=test_dataset, batch_size=batch_size, shuffle=False, num_workers=2
    )

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)

    multiBenchmarker = ForwardGradMultiBench(
        model=model,
        split_spec=split_configs[dist.get_world_size() - 2],
        forward_learner=learner,
        train_dataloader=train_dataloader,
    )

    if DETAILED:
        multiBenchmarker.runDetailed(filename=f"detailed_resnet18_cifar10_benchmarks{dist.get_world_size()}/benchmarks")
    else:
        multiBenchmarker.runAccuracy(
            test_dataloader=test_dataloader, epochs=200, filename=f"acc_resnet18_cifar10_benchmarks{dist.get_world_size()}/benchmark"
        )

    print(f"[{dist.get_rank()}]: Done")

    destroy_process_group()


if __name__ == "__main__":
    main()
