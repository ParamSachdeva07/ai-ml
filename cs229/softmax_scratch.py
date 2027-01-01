import numpy as np
import torch

class SoftmaxClassifier:
    def __init__(self, input_size, output_size):
        self.weights = np.random.randn(input_size, output_size) * 0.01
        self.n_classes = output_size
        self.n_features = input_size

    def softmax(self, x):
        out = np.exp(x) / np.sum(np.exp(x))
        return out

    def forward(self, x):
        return self.softmax(self.weights.transpose() @ x)

    def train(self, data, labels, epochs, lr):
        for epoch in range(epochs):
            grad = np.zeros_like(self.weights)
            for label in range(self.n_classes):
                for theta in range(self.n_features):
                    update = 0
                    for x in range(len(data)):
                        pred = self.forward(data[x])
                        update += (data[x][theta] if label == labels[x] else 0) - pred[label] * data[x][theta]
                    grad[theta, label] = update

            self.weights += lr * grad / len(data)


xy = np.loadtxt('./fruits.csv', delimiter=',', skiprows=1)
X = xy[:, :-1]
y = xy[:, -1].astype(int)

np.random.seed(42)
order = np.random.permutation(len(X))     # the numbers 0-599 in random order
cut = int(0.8 * len(X))                   # 480

train_idx, test_idx = order[:cut], order[cut:]
X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

model = SoftmaxClassifier(input_size=5, output_size=4)
model.train(X_train, y_train, epochs=50, lr=0.05)

correct = 0
for i in range(len(X_test)):
    pred = model.forward(X_test[i])
    if pred.argmax() == y_test[i]:
        correct += 1

print(f'test accuracy: {correct / len(X_test):.3f}')
