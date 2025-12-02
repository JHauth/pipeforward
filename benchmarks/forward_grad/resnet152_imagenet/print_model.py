import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from torch.distributed.pipelining import pipeline, SplitPoint

from pipeforward.benchmark.forward_grad_multi_bench import printModelWithSplit


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} device")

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

    batch_size = 64

    train_dataloader = DataLoader(
        training_data,
        batch_size=batch_size,
        shuffle=True,
    )

    model = models.resnet152(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 10)
    example_input, target = next(iter(train_dataloader))
    split_spec = {
        "layer2.1": SplitPoint.BEGINNING,
    }

    printModelWithSplit(
        model=model,
        example_input=example_input,
        split_spec=split_spec,
        should_split=True,
    )


if __name__ == "__main__":
    main()
