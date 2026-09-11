import pandas as pd
import math
from scipy.stats import norm

personA = pd.read_csv("personKeyTimingA.txt", sep=',', header=None)
personB = pd.read_csv("personKeyTimingB.txt", sep=',', header=None)
unknown = pd.read_csv("email.txt", sep=',', header=None)

keystrokesA = list(personA.iloc[:, 0])
keystrokesA.insert(0, 0)
keystrokesB = list(personB.iloc[:, 0])
keystrokesB.insert(0, 0)
keystrokesUnknown = list(unknown.iloc[:, 0])
keystrokesUnknown.insert(0, 0)


totalA = 0
totalSquaredA = 0
for x in range(1, len(keystrokesA)):
    totalA += (keystrokesA[x] - keystrokesA[x-1])
    totalSquaredA += (keystrokesA[x] - keystrokesA[x-1])**2

totalB = 0
totalSquaredB = 0
for x in range(1, len(keystrokesB)):
    totalB += (keystrokesB[x] - keystrokesB[x-1])
    totalSquaredB += (keystrokesB[x] - keystrokesB[x-1])**2

totalUnknown = 0
totalSquaredUnknown = 0
for x in range(1, len(keystrokesUnknown)):
    totalUnknown += (keystrokesUnknown[x] - keystrokesUnknown[x-1])
    totalSquaredUnknown += (keystrokesUnknown[x] - keystrokesUnknown[x-1])**2


expectationA = totalA / (len(keystrokesA)-1)
expectationB = totalB / (len(keystrokesB)-1)
expectationUnknown = totalUnknown / (len(keystrokesUnknown)-1)

expectationSquaredA = totalSquaredA / (len(keystrokesA)-1)
expectationSquaredB = totalSquaredB / (len(keystrokesB)-1)
expectationSquaredUnknown = totalSquaredUnknown / (len(keystrokesUnknown)-1)


varianceA = expectationSquaredA - expectationA**2
varianceB = expectationSquaredB - expectationB**2
varianceUnknown = expectationSquaredUnknown - expectationUnknown**2

print(f"Person A: mean: {expectationA}, variance: {varianceA}")
print(f"Person B: mean: {expectationB}, variance: {varianceB}")
print(f"Unknown: mean: {expectationUnknown}, variance: {varianceUnknown}")

def densityA(time):
    return norm.logpdf(time, loc=expectationA, scale=math.sqrt(varianceA))

def densityB(time):
    return norm.logpdf(time, loc=expectationB, scale=math.sqrt(varianceB))


llA = 0
llB = 0

for x in range(1, len(keystrokesUnknown)):
    keystroke = (keystrokesUnknown[x] - keystrokesUnknown[x-1])
    llA += densityA(keystroke)
    llB += densityB(keystroke)

print(llA, llB)