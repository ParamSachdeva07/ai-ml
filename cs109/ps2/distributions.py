from random import random
import time
import matplotlib.pyplot as plt

def Bernoulli(p = 0.4):
    if random() < p:
        return 1
    return 0

def Bin(n = 20, p = 0.4):
    total = 0
    for x in range(n):
        total += Bernoulli(p)
    return total

def geo(p = 0.03):
    total = 0

    while successes != 1:
        out = Bernoulli(p)
        total += 1
        if out:
            successes = 1

    return total


def negBin(k = 5, p = 0.03):
    total = 0
    successes = 0
    while successes != k:
        out = Bernoulli(p)
        total += 1
        if out:
            successes += 1
    
    return total

def Poi(r = 3.1):
    milliseconds = 60000
    probability = r / milliseconds
    total = 0
    for x in range(milliseconds):
        if random() < probability:
            total += 1
    return total

def exp(lmbda = 3):
    milliseconds = 60000  
    p = lmbda / milliseconds
    
    time_elapsed = 0
    
    while Bernoulli(p) == 0:
        time_elapsed += 1
        
    return time_elapsed / milliseconds
    
def plot(dist = Bin, size = 2000):
    samples = [dist() for x in range(size)]
    plt.hist(samples, bins = 30)
    plt.title(dist.__name__)
    plt.show()

plot(exp)
# plot(geo); plot(negBin)               # also fast
# plot(Poi, size = 3000)               # Poi & exp run 60000 steps per sample:
# plot(exp, size = 3000)               # keep size small or they crawl
