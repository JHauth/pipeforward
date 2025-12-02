import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Resolve your dataset path via the environment variable
root = os.path.join(os.environ["DATASETS"], "imagenet-2012", "original", "imagenet-raw", "ILSVRC", "Data", "CLS-LOC")
train_dir = os.path.join(root, "train")
test_dir = os.path.join(root, "val")

# Data augmentation and normalization
transform_train = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

transform_val = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Datasets
train_dataset = datasets.ImageFolder(train_dir, transform=transform_train)
test_dataset = datasets.ImageFolder(test_dir, transform=transform_val)

# DataLoaders (tune num_workers for your HPC)
train_dataloader = DataLoader(train_dataset, batch_size=256, shuffle=True, num_workers=2, pin_memory=True)
test_dataloader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

# Quick check
print(f"Train samples: {len(train_dataset)}")
print(f"Val samples: {len(test_dataset)}")
print(f"Classes: {len(train_dataset.classes)}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Simple linear model to test the pipeline
# Takes flattened 224x224x3 images → outputs 1000 logits
class SimpleLinearModel(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(3 * 224 * 224, num_classes)

    def forward(self, x):
        x = self.flatten(x)
        x = self.fc(x)
        return x

model = SimpleLinearModel(num_classes=len(train_dataset.classes)).to(device)

# Use a dummy optimizer and loss
optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# Check first few batches
for batch_idx, (images, targets) in enumerate(train_dataloader):
    images, targets = images.to(device), targets.to(device)

    # Forward + loss
    outputs = model(images)
    loss = criterion(outputs, targets)

    print(f"Batch {batch_idx:03d} | images: {images.shape} | loss: {loss.item():.4f}")

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if batch_idx == 2:  # only test a few batches
        break

