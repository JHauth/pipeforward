from typing import Dict, Mapping
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
from torch.distributed import init_process_group, destroy_process_group
import os

from pipeforward.learner.forward_gradient import (
    ForwardGradLearner,
    ForwardPipelineStage,
    ForwardScheduler,
)


# A sample custom model with multiple layers
class NN1(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits


class NN2(nn.Module):
    def __init__(self):
        super().__init__()

        self.linear_relu_stack = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
        )

    def forward(self, x):
        logits = self.linear_relu_stack(x)
        return logits


class NN3(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(512, 10),
        )

    def forward(self, x):

        logits = self.linear_relu_stack(x)
        return logits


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
    models = [NN1(), NN2(), NN3()]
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

    stages = ForwardPipelineStage.create_stages_from_modules(models, learner)

    g = torch.Generator()
    g.manual_seed(42)

    batch_size = 64

    train_dataloader = DataLoader(training_data, batch_size=batch_size, shuffle=True, generator=g)
    test_dataloader = DataLoader(test_data, batch_size=batch_size, shuffle=True, generator=g)

    scheduler = ForwardScheduler(stages=stages)

    # scheduler.train(dataloader=train_dataloader, epochs=4, save_every=6)
    # _in = torch.ones((1, 28, 28), dtype=torch.float32).to(device="cuda")
    res, loss = scheduler.forward_eval(dataloader=test_dataloader)
    if dist.get_rank() == 2:
        print(f"[{dist.get_rank()}]: Calculated res: {res[0]}")
        print(f"[{dist.get_rank()}]: Calculated loss: {loss[0]}")

    print(f"[{dist.get_rank()}]: Done")

    destroy_process_group()


if __name__ == "__main__":
    main()
