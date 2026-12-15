import torch
import numpy as np

x = torch.rand(2, 2)
y = torch.rand(2, 2)
print(x)
x.div_(y)
print(x)

z = torch.rand(5, 3)

print(z)
print(z[0, :])

print(torch.rand(1, 1).item())

w = torch.rand(4, 4)
print(w)

w = w.view(2, 8)
print(w)

a = torch.ones(5)

b = a.numpy()
print(a, b)

c = np.ones(5)

print(c)

d = torch.from_numpy(c)

c += 1

print(c)
print(d)



