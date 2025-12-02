import argparse
from typing import Dict, Mapping
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.transforms import ToTensor

from pipeforward.benchmark.benchmark_config import BenchmarkConfig
from pipeforward.learner.forward_gradient import ForwardGradLearner
from pipeforward.learner.forward_gradient.forward_single_trainer import (
    ForwardSingleTrainer,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Forward Gradient Benchmark with configurable LR and Scheduler")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate for optimizer")
    parser.add_argument("--scheduler", type=float, default=8e-5, help="Scheduler decay rate")
    return parser.parse_args()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} device")

    args = parse_args()
    LR = args.lr
    SCHEDULER = args.scheduler

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x.repeat(3, 1, 1)),  # grayscale to 3 channels
        ]
    )

    training_data = datasets.FashionMNIST(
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

    # Create data loaders.
    train_dataloader = DataLoader(training_data, batch_size=batch_size, num_workers=2)
    test_dataloader = DataLoader(test_data, batch_size=batch_size, num_workers=2)

    # Instantiate the model and prepare input
    model = models.resnet152(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    loss_fn = nn.CrossEntropyLoss()

    def create_optimizer(model):
        return torch.optim.Adam(model.parameters(), lr=LR)

    def default_tangent_generator(
        params: Mapping[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        return {name: torch.randn_like(p) for name, p in params.items()}

    learner = ForwardGradLearner(
        loss_fn=loss_fn,
        optimizer_fn=create_optimizer,
        device=device,
        tangent_generator=default_tangent_generator,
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
        benchmark_details=True,
        get_correct=get_correct,
        output_file_name="detailed_single_resnet152_results/benchmark"
    )

    trainer = ForwardSingleTrainer(
        model=model,
        learner=learner,
        train_dataloader=train_dataloader,
        device=device,
        benchmark_config=benchmark_config,
    )

    trainer.train(50)


if __name__ == "__main__":
    main()
