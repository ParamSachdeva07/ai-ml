import torch
import torch.nn as nn
import numpy as np

loss = nn.CrossEntropyLoss()

y = torch.tensor([2, 0, 1])
y_pred_good = torch.tensor([[0.1, 1.0, 8], [2.0, 1.0, 0.1], [0.1, 1.0, 0.1]])


l1 = loss(y_pred_good, y)


print(l1)

a, b = torch.max(y_pred_good, 1)
print(a, b)
