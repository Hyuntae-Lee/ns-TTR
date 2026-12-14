"""Via-to-via spread of the baseline reflection peak, plain vs normalised by the shortest pulse (81 vias x 2 faces)."""
import csv
from collections import defaultdict
import numpy as np
rows = [x for x in csv.DictReader(open(r"D:\projects\ns-TTR Simulator\git\src\results\ct_vias_dual_pulse\cases.csv", encoding="utf-8-sig")) if x["config"] in "ac"]
P = defaultdict(dict); T = defaultdict(dict)
for x in rows:
    P[(x["id"], x["config"])][int(x["k"])] = float(x["P_base"]); T[(x["id"], x["config"])][int(x["k"])] = float(x["P_target"])
keys = sorted(P)
B = np.array([[P[k][j] for j in range(9)] for k in keys]); V = np.array([[T[k][j] for j in range(9)] for k in keys])
print("faces", len(keys))
for name, A in (("plain", B), ("/k0", B / B[:, :1]), ("/k1", B / B[:, 1:2]), ("/k2", B / B[:, 2:3]), ("/k3", B / B[:, 3:4])):
    m = A / np.median(A, axis=0)
    print(f"{name:6s} std %", " ".join(f"{s*100:5.2f}" for s in m.std(axis=0, ddof=1)), "| 1.48 MAD %", " ".join(f"{1.4826*np.median(abs(c-np.median(c)))*100:5.2f}" for c in m.T))
