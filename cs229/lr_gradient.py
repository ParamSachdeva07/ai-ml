import torch
import torch.nn as nn

X = torch.tensor([[1, 2], [2, 3], [3, 4], [4, 5]], dtype=torch.float32)
Y = torch.tensor([[2], [4], [6], [8]], dtype=torch.float32)

n_samples, n_features = X.shape

input_size = n_features
output_size = 1

model = nn.Linear(input_size, output_size)

X_test = torch.tensor([5, 6], dtype=torch.float32)

print(f"prediction f(5): {model(X_test)}")

learning_rate = 0.01
n_iters = 71

loss = nn.MSELoss()
optimiser = torch.optim.SGD(model.parameters(), lr=learning_rate)
