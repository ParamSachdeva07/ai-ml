import torch
from torchviz import make_dot

x = torch.tensor([-1.25, -1.25, -1.25], requires_grad=True)
print(x)

y = x + 2
print(y)  

z = y * y * 2
print(z)

z = z.mean()
print(z)

z.backward()

print(x.grad)
