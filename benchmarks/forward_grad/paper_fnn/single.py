import argparse
import torch
from torch import nn, optim
import torchvision
import torchvision.transforms as transforms
import numpy as np

from pipeforward.benchmark.benchmark_config import BenchmarkConfig
from pipeforward.benchmark.paper_fnn_model import FNN
from pipeforward.learner.forward_gradient.forward_single_trainer import (
    ForwardSingleTrainer,
)
from pipeforward.learner.forward_gradient.learner import ForwardGradLearner

def parse_args():
    parser = argparse.ArgumentParser(description="Forward Gradient Benchmark with configurable LR and Scheduler")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate for optimizer")
    parser.add_argument("--scheduler", type=float, default=8e-5, help="Scheduler decay rate")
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

    model = FNN()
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
        output_file_name="single_fnn_results/benchmark",
    )

    trainer = ForwardSingleTrainer(
        model=model,
        learner=learner,
        train_dataloader=train_dataloader,
        device=device,
        benchmark_config=benchmark_config,
    )

    trainer.train(100)

if __name__ == "__main__":
    main()