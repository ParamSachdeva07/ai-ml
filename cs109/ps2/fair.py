files = ["ditherSequence1.txt", "ditherSequence2.txt"]

for x in files:
    tails = 0
    heads = 0
    with open(x) as f:
        text = f.read()
        for x in text:
            if x == "T":
                tails += 1
            if x == "H":
                heads += 1

    print(f"Heads: {heads} Tails: {tails}")


for x in files:
    tailsMax = 0
    headsMax = 0
    with open(x) as f:
        text = f.read()
        for x in range(len(text)):
            if text[x] == "T":
                tailsContinuous = 0
                for y in range(len(text)-x):
                    if text[x+y] == "T":
                        tailsContinuous += 1
                    else:
                        break
                tailsMax = max(tailsMax, tailsContinuous)
            if text[x] == "H":
                headsContinuous = 0
                for z in range(len(text)-x):
                    if text[x+z] == "H":
                        headsContinuous += 1
                    else:
                        break
                headsMax = max(headsMax, headsContinuous)
    print(f"Max Continuous heads: {headsMax} Max Continuous Tails: {tailsMax}")
   