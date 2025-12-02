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
    
    root = os.path.join(os.environ["DATASETS"], "imagenet-2012", "original", "imagenet-raw", "ILSVRC", "Data", "CLS-LOC")
    train_dir = os.path.join(root, "train")
    test_dir = os.path.join(root, "val")

    args = parse_args()
    LR = args.lr
    SCHEDULER = args.scheduler

    transform_train = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

    transform_test = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = datasets.ImageFolder(train_dir, transform=transform_train)
    test_dataset = datasets.ImageFolder(test_dir, transform=transform_test)

    batch_size = 64

    loss_fn = nn.CrossEntropyLoss()

    def create_optimizer(model):
        return torch.optim.Adam(model.parameters(), lr=LR)


    learner = ForwardGradLearner(
        loss_fn=loss_fn,
        optimizer_fn=create_optimizer,
        device=device,
    )

    train_dataloader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True
    )
    test_dataloader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True
    )

    model = models.resnet152(weights=None)

    multiBenchmarker = ForwardGradMultiBench(
        model=model,
        split_spec=split_configs[dist.get_world_size() - 2],
        forward_learner=learner,
        train_dataloader=train_dataloader,
    )

    # multiBenchmarker.runAccuracy(
    #     test_dataloader=test_dataloader, epochs=10, filename=f"acc_resnet152_benchmarks{dist.get_world_size()}/benchmark"
    # )
    multiBenchmarker.runDetailed(filename=f"detailed_resnet152_benchmarks{dist.get_world_size()}/benchmarks")

    print(f"[{dist.get_rank()}]: Done")

    destroy_process_group()


if __name__ == "__main__":
    main()
