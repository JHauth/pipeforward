import argparse
import torch
from torch import nn, optim
import torchvision
from torchvision import datasets, transforms, models
import torchvision.transforms as tf
import numpy as np

from pipeforward.benchmark.benchmark_config import BenchmarkConfig
from pipeforward.benchmark.paper_fnn_model import FNN
from pipeforward.learner.forward_gradient.forward_single_trainer import (
    ForwardSingleTrainer,
)
from pipeforward.learner.forward_gradient.learner import ForwardGradLearner

def parse_args():
    parser = argparse.ArgumentParser(description="Forward Gradient Benchmark with configurable LR and Scheduler")
    parser.add_argument("--lr", type=float, default=5e-2, help="Learning rate for optimizer")
    parser.add_argument("--momentum", type=float, default=5e-4, help="Momentum for optimizer")
    parser.add_argument("--wd", type=float, default=0.9, help="Weight decay for optimizer")
    args = parser.parse_args()
    print("=== Training Configuration ===")
    for k, v in vars(args).items():
        print(f"{k.upper():>12}: {v}")
    print("==============================")
    return args

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} device")

    args = parse_args()

    LR = args.lr
    WD = args.wd
    MOMENTUM = args.momentum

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

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)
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

    def get_loss_fn(loss: torch.Tensor):
        return loss[0].item()

    def get_correct(pred: torch.Tensor, target: torch.Tensor) -> int:
        return int((pred[..., 0].argmax(1) == target).type(torch.float).sum().item())

    benchmark_config = BenchmarkConfig(
        enabled=True,
        get_loss=get_loss_fn,
        test_per_epoch=True,
        test_dataloader=test_dataloader,
        benchmark_mem=True,
        get_correct=get_correct,
        output_file_name="single_resnet18_cifar_10_results/benchmark",
    )

    trainer = ForwardSingleTrainer(
        model=model,
        learner=learner,
        train_dataloader=train_dataloader,
        device=device,
        benchmark_config=benchmark_config,
    )

    trainer.train(200)

if __name__ == "__main__":
    main()