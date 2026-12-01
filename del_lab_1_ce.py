import numpy as np
import torch
import datasets
import huggingface_hub

print("Deep Learning Lab Ready!")
print("NumPy:", np.__version__)
print("PyTorch:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())

from datasets import load_dataset
from huggingface_hub import HfApi, model_info
api = HfApi()

print("Available Datasets:")
for ds in list(api.list_datasets(limit=5)):
    print(ds.id)

dataset = load_dataset("cornell-movie-review-data/rotten_tomatoes")

print("\nDataset Information:")
print(dataset)

print("\nSample Data:")
print(dataset["train"][0])

model = model_info("distilbert/distilbert-base-uncased")

print("\nModel Information:")
print("Model ID:", model.modelId)
print("Model Card:", model.card_data)


def convolution(img, kernel, stride=1, padding=0):
    img = np.pad(img, padding)
    h, w = img.shape
    kh, kw = kernel.shape

    oh = (h-kh)//stride + 1
    ow = (w-kw)//stride + 1
    output = np.zeros((oh, ow))

    for i in range(oh):
        for j in range(ow):
            region = img[i*stride:i*stride+kh,
                         j*stride:j*stride+kw]
            output[i,j] = np.sum(region * kernel)

    return output

def max_pool(img, size=2, stride=2):
    h, w = img.shape
    output = np.zeros(((h-size)//stride+1,
                       (w-size)//stride+1))

    for i in range(output.shape[0]):
        for j in range(output.shape[1]):
            region = img[i*stride:i*stride+size,
                         j*stride:j*stride+size]
            output[i,j] = np.max(region)

    return output

img = np.array([[1,2,3,4],
                [5,6,7,8],
                [9,10,11,12],
                [13,14,15,16]])

kernel = np.ones((2,2))

print("Original Image:\n", img)
print("\nConvolution:\n", convolution(img, kernel))
print("\nStride 2:\n", convolution(img, kernel, stride=2))
print("\nPadding:\n", convolution(img, kernel, padding=1))
print("\nMax Pooling:\n", max_pool(img))

kernel3 = np.ones((3,3))

print("3x3 Kernel Convolution:")
print(convolution(img, kernel3))

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
transform = transforms.ToTensor()

train_data = datasets.CIFAR10(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

test_data = datasets.CIFAR10(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64)

print("Training Images:", len(train_data))
print("Testing Images:", len(test_data))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32*8*8, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.fc(self.conv(x))

model = CNN()

print(model)

device = torch.device("cpu")

model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(2):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        output = model(images)
        loss = criterion(output, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print("Epoch:", epoch+1,
          "Loss:", round(total_loss/len(train_loader), 4))

model.eval()

correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        output = model(images)
        predictions = output.argmax(1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

accuracy = 100 * correct / total

print("Test Accuracy:", round(accuracy, 2), "%")
