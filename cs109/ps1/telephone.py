import csv
from loadCsvExample import loadCsvData, printData

priorData = loadCsvData('prior.csv')
conditional = loadCsvData('conditional.csv')

normalisation = 0

for x in range(4):
    for y in range(4):
        normalisation += conditional[x][y] * priorData[x][y]

posterior = [[0 for x in range(4)] for y in range(4)]

for x in range(4):
    for y in range(4):
        posterior[x][y] = round((conditional[x][y] * priorData[x][y]) / normalisation, 3)


printData(posterior)
