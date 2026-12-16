import torch
import torch.nn as nn
import numpy as np
from sklearn import datasets
import matplotlib.pyplot as plt

X_numpy, y_numpy = datasets.make_regression(n_samples=100, n_features=1, noise=20, random_state=1)

X = torch.from_numpy(X_numpy.astype(np.float32))
y = torch.from_numpy(y_numpy.astype(np.float32))

y = y.view(y.shape[0], 1)

n_samples, n_features = X.shape

input_size = n_features
output_size = n_features

model = nn.Linear(input_size, output_size)

criterion = nn.MSELoss()

lr = 0.01

epochs = 100
optimiser = torch.optim.SGD(model.parameters(), lr=lr)

for x in range(epochs):
    y_pred = model(X)

    l = criterion(y, y_pred)

    l.backward()

    optimiser.step()

    optimiser.zero_grad()



for x in model.parameters():
    print(x)

predicted = model(X).detach().numpy()
plt.plot(X_numpy, y_numpy, "ro")
plt.plot(X_numpy, predicted, "b")
plt.show()