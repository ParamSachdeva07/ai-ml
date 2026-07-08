import csv
from loadCsvExample import loadData, printData

data = loadData("bats.csv")

totalBats = len(data)
ebolaBats = list(filter(lambda row: row[-1] == 'True', data))

ebolaProb = len(ebolaBats) / totalBats

geneProbabilites = [0 for x in range(5)]

for x in range(5):
    genexBats = list(filter(lambda row: row[x] == "True", data))
    prob = len(genexBats) / totalBats
    geneProbabilites[x] = prob
    print(f"The probability of gene {x+1} is {len(genexBats) / totalBats}")

print(geneProbabilites, ebolaProb)
