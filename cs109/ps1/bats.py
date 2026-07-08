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

for x in range(5):
    genexBats = list(filter(lambda row: row[x] == "True", data))
    combinedBats = list(filter(lambda row: row[x] == "True" and row[-1] == "True", data))

    genexProb = len(genexBats) / totalBats
    combinedProb = len(combinedBats) / totalBats
    print(f"P({x+1} and Ebola Gene): {combinedProb}, independence: {genexProb * ebolaProb}")

for x in range(2, 5):
    combinedBats = list(filter(lambda row: row[x] == "True" and row[-1] == "True", data))
    genexBats = list(filter(lambda row: row[x] == "True", data))

    genexProb = len(genexBats) / totalBats
    combinedProb = len(combinedBats) / totalBats
    conditional = combinedProb / genexProb
    print(f"P({x+1} given E): {conditional}")