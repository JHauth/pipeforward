import argparse
import os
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

    root = os.path.join(os.environ["DATASETS"], "imagenet-2012", "original", "imagenet-raw", "ILSVRC", "Data", "CLS-LOC")
    train_dir = os.path.join(root, "train")
    test_dir = os.path.join(root, "val")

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

    batch_size = 64

    train_dataset = datasets.ImageFolder(train_dir, transform=transform_train)
    val_dataset = datasets.ImageFolder(test_dir, transform=transform_test)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = models.resnet152(weights=None)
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

    trainer.train(10)


if __name__ == "__main__":
    main()
