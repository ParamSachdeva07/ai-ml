from math import exp
import numpy as np
from random import random

class LogisticRegression:
    def __init__(self, parameters = 4):
        self.parameters = np.zeros(parameters + 1, dtype=float)

    def sigmoid(self, x):
        return 1 / (1+ np.exp(-x))

    def derivative_sigmoid(self, x):
        return self.sigmoid(x) * (1 - self.sigmoid(x))

    def predict(self, data):
        data = np.array([1] + data)
        if len(data) != len(self.parameters):
            print("input not valid")
            return
        else:
            return self.sigmoid(np.dot(data, self.parameters))


    def train(self, data, steps = 10000, rate = 0.001):
        for i in range(steps):
            '''
            # old multi-loop approach
        
            for x in range(len(self.parameters)):
                grad = 0
                for y in range(len(data)):
                    features = [1] + data[y][0]
                    grad += (data[y][1]- self.predict(data[y][0])) * features[x]
                self.parameters[x] += rate * grad'''

            for y in range(len(data)):
                error = data[y][1] - self.predict(data[y][0])
                self.parameters += rate * error * np.array([1] + data[y][0])
            

def getData(file):
    data = []
    with open(file) as f:
        for line in f:
            left, right = line.split(":")
            data.append([[int(x) for x in left.split()], int(right)])
    return data

class Test:
    def __init__(self, model, testData):
        self.model = model
        self.data = testData

    def getAccuracy(self):
        total = 0
        correct = 0
        for x in self.data:
            total += 1
            if self.model.predict(x[0]) < 0.5 and x[1] == 0 or self.model.predict(x[0]) > 0.5 and x[1] == 1:
                correct += 1
            
        print(f"tested: {total}, correctly classified: {correct} total accuracy: {correct / total}")
        
model = LogisticRegression(20)
model.train(getData('ancestry-train.txt'))

test = Test(model, getData('ancestry-test.txt'))
test.getAccuracy()
