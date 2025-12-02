from typing import Dict, Mapping
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

from pipeforward.learner.forward_gradient import ForwardGradLearner


# A sample custom model with multiple layers
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        learner: ForwardGradLearner,
        train_dataloader,
        test_dataloader,
        device: torch.device,
    ):
        self._learner = learner
        self._learner.set_model(model)
        self._train_dataloader = train_dataloader
        self._test_dataloader = test_dataloader
        self._device = device

    def train_one_epoch(self, epoch: int):
        size = len(self._train_dataloader.dataset)
        for batch, (X, y) in enumerate(self._train_dataloader):
            X, y = X.to(self._device), y.to(self._device)
            out = self._learner.forward_train(X)
            loss_dual = self._learner.get_loss(out, y)
            self._learner.step(loss_dual, epoch, batch)

            if batch % 100 == 0:
                loss, current = loss_dual[0].item(), (batch + 1) * len(X)
                print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

    def test(self):
        size = len(self._test_dataloader.dataset)
        num_batches = len(self._test_dataloader)
        self._learner.model.eval()
        test_loss, correct = 0, 0
        with torch.no_grad():
            for X, y in self._test_dataloader:
                X, y = X.to(self._device), y.to(self._device)
                pred = self._learner.forward_train(X)
                test_loss += self._learner.get_loss(pred, y)
                # test_loss is currently primal and dual
                test_loss = test_loss[..., 0].item()
                correct += (pred[..., 0].argmax(1) == y).type(torch.float).sum().item()
        test_loss /= num_batches
        correct /= size
        print(
            f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n"
        )

    def train(self, epochs: int):
        for epoch in range(epochs):
            print(f"Epoch {epoch+1}")
            self.train_one_epoch(epoch)
            self.test()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    batch_size = 64

    # Create data loaders.
    train_dataloader = DataLoader(training_data, batch_size=batch_size)
    test_dataloader = DataLoader(test_data, batch_size=batch_size)

    # Instantiate the model and prepare input
    model = NeuralNetwork()
    loss_fn = nn.CrossEntropyLoss()

    def create_optimizer(model):
        return torch.optim.SGD(model.parameters(), lr=1e-1)

    def default_tangent_generator(
        params: Mapping[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        return {name: torch.randn_like(p).to(device) for name, p in params.items()}

    learner = ForwardGradLearner(
        loss_fn=loss_fn,
        optimizer_fn=create_optimizer,
        device=device,
        grad_clipping=10.0,
        tangent_generator=default_tangent_generator,
    )

    trainer = Trainer(
        model=model,
        learner=learner,
        train_dataloader=train_dataloader,
        test_dataloader=test_dataloader,
        device=device,
    )

    trainer.train(5)


if __name__ == "__main__":
    main()
