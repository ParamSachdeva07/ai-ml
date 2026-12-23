import torch
import torch.nn as nn
import torchvision
import numpy
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import torch.nn.functional as F
from torch.utils.data import DataLoader

num_epochs = 30
batch_size = 4
learning_rate = 0.01

transform = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ]
)

train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)

test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(dataset=train_dataset, shuffle=True, batch_size=batch_size)

test_loader = DataLoader(dataset=test_dataset, shuffle=False, batch_size=batch_size)

classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

class ConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(16*5*5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))   # (N, 6, 14, 14)
        x = self.pool2(F.relu(self.conv2(x)))   # (N, 16, 5, 5)
        x = x.view(-1, 16*5*5)                  # (N, 400)
        x = F.relu(self.fc1(x))                 # (N, 120)
        x = F.relu(self.fc2(x))                 # (N, 84)
        return self.fc3(x)   
model = ConvNet()

criterion = nn.CrossEntropyLoss()
optimiser = torch.optim.SGD(model.parameters(), lr=learning_rate)

n_total_steps = len(train_loader)

for epoch in range(num_epochs):
    for i, (images, labels) in enumerate(train_loader):

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        
        if (i+1) % 2000 == 0:
            print(f"Epoch {epoch + 1} step {i+1} loss {loss.item():.4f}")


print("training finished")


with torch.no_grad():
    n_correct = 0
    n_samples = 0
    n_class_correct = [0 for x in range(10)]
    n_class_samples = [0 for x in range(10)]
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        n_samples += labels.size(0)
        n_correct += (predicted == labels).sum().item()

        for i in range(batch_size):
            label = labels[i]
            pred = predicted[i]
            if label == pred:
                n_class_correct[label] += 1

            n_class_samples[label] += 1

    acc = 100 * n_correct / n_samples

print(acc)
