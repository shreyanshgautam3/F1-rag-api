import json


with open("results_k10.json", encoding="utf-8") as f:
    r10 = json.load(f)

with open("scores_k5.json", encoding="utf-8") as f:
    s5 = json.load(f)

with open("scores_k10.json", encoding="utf-8") as f:
    s10 = json.load(f)

keep = [i for i, r in enumerate(r10) if r["answer"].strip()]


def mean(scores, key, idx):
    return sum(scores[i][key] for i in idx) / len(idx)

everyone = range(len(s10))
for name, idx in [("all 27 (empty answer counted as 0)", everyone), (f"{len(keep)} answered, same questions at both K", keep)]:
    print(name)
    print(f"    K=5     Faithfulness={mean(s5, 'faithfulness', idx):.3f}    Correctness={mean(s5, 'correctness', idx):.3f}")
    print(f"    K=10    Faithfulness={mean(s10, 'faithfulness', idx):.3f}   Correctness={mean(s10, 'correctness', idx):.3f}")