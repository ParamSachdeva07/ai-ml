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



for epoch in range(n_iters):
    y_pred = model(X)

    l = loss(Y, y_pred) #calculate loss

    l.backward() #use computation graph to store the gradients in the w.grad (leaf / where requires_grad is set True)

    optimiser.step() #since optimiser has w as argument, it can apply pdate to it

    optimiser.zero_grad() #reset accumulated gradient in argument w to zero
    [w, b] = model.parameters()
    if epoch % 1 == 0: 
         print(f"epoch {epoch + 1}: w = {w.data}, loss: {l:.8f}")

print(f"prediction after training: f(5) = {model(torch.tensor([5.0, 6.0], dtype=torch.float32))}")

for param in model.parameters():
    print(param)