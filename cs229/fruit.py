import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split

class Fruits(Dataset):
    def __init__(self):
        super().__init__()
        xy = np.loadtxt('./fruits.csv', delimiter=',',dtype=np.float32, skiprows=1)

        self.x = torch.from_numpy(xy[:, :-1])
        self.y = torch.from_numpy(xy[:, -1]).long()
        self.n_samples = xy.shape[0]

    def __getitem__(self, index):
        return self.x[index], self.y[index] 

    def __len__(self):
        return self.n_samples

class FruitClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(5, 4)

    def forward(self, x):
        return self.linear(x)

epochs = 100
batch_size = 10
lr = 0.01

dataset = Fruits()

train, test = random_split(dataset, [0.8, 0.2])

dataloader = DataLoader(dataset=train, batch_size=batch_size, shuffle=True)

model = FruitClassifier()

criterion = nn.CrossEntropyLoss()

optimiser = torch.optim.SGD(model.parameters(), lr=lr)

for x in range(epochs):
    for x, y in dataloader:
        y_pred = model(x)
        l = criterion(y_pred, y)
        l.backward()
        optimiser.step()
        optimiser.zero_grad()

for x in model.parameters():
    print(x)


score = 0
with torch.no_grad():
    for x, y in test:
        pred = model(x)
        if pred.argmax().item() == y.item():
            score += 1

print(score / len(test))

