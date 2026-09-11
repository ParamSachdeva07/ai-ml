from scipy.stats import beta, norm
from random import random
import matplotlib.pyplot as plt

p = beta.cdf(0.5, 9, 4)
#print(1-p)

def X():
    total = 0
    for x in range(100):
        n = random()
        total += random()
    return int(total)

def simulate(n = 100):
    arr = [0 for x in range(100)]
    for x in range(n):
        val = X()
        arr[val] += 1

    print(arr[47] / n)
    
    plt.bar(range(100), arr)
    plt.xlabel("value of X")
    plt.ylabel("frequency")
    plt.title("Distribution of X over 100,000 trials")
    plt.show()

    

simulate()
    