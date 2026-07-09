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
