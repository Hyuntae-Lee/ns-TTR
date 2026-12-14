"""From shallow_main.json: detection-limit diameters, half-rise pulse width, depth inversion under noise (w5/4)."""
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
J = json.load(open(Path(__file__).parent / "shallow_main.json"))
tau = np.array(J["taus"]); lt = np.log(tau)
for w in (5, 10, 20, 30):
    R = {(o["depth"], o["dia"]): np.array(o["r"]) for o in J["rows"] if o["pump"] == w}
    ds = sorted({k[0] for k in R}); Ds = sorted({k[1] for k in R})
    print(f"\nspot {w}: limit diameter um (volume um3) [log-log interpolation], computed range D {Ds[0]}-{Ds[-1]}")
    for d in ds:
        m = np.array([R[(d, D)].max() for D in Ds]); s = []
        for c in (0.003, 0.005, 0.01, 0.02, 0.03):
            if m[-1] < c: s.append(f">{Ds[-1]}")
            elif m[0] >= c: s.append(f"<{Ds[0]}")
            else:
                x = np.exp(np.interp(np.log(c), np.log(m), np.log(Ds))); s.append(f"{x:.1f} ({np.pi/6*x**3:.0f})")
        print(f"  top {d:>2}: ", "  ".join(f"{c}:{v}" for c, v in zip(("0.3%", "0.5%", "1%", "2%", "3%"), s)))
R = {(o["depth"], o["dia"]): np.array(o["r"]) for o in J["rows"] if o["pump"] == 5}
ds = sorted({k[0] for k in R}); Ds = sorted({k[1] for k in R})
print("\npulse width at half of max r, us (rows depth, cols dia", Ds, ")")
for d in ds:
    row = []
    for D in Ds:
        r = R[(d, D)]; i = np.argmax(r >= 0.5 * r.max()); f = (0.5 * r.max() - r[i-1]) / (r[i] - r[i-1])
        row.append(np.exp(lt[i-1] + f * (lt[i] - lt[i-1])) * 1e6)
    print(f"  {d:>2}", " ".join(f"{x:7.2f}" for x in row))
cube = np.log(np.maximum([[R[(d, D)] for D in Ds] for d in ds], 1e-6))
ip = RegularGridInterpolator((np.log(ds), np.log(Ds)), cube, method="linear")
fd, fD = np.geomspace(2, 50, 70), np.geomspace(5, 30, 45)
lib = np.exp(ip(np.array([[np.log(a), np.log(b)] for a in fd for b in fD])))
par = np.array([[a, b] for a in fd for b in fD])
rng = np.random.default_rng(1)
idx = lambda us: [int(np.argmin(abs(tau - u * 1e-6))) for u in us]
SETS = {"5 of report(<=172us)": idx([.0172, .431, 6.9, 172]), "presets<=172 (7)": idx([.0172, .069, .431, 1.72, 6.9, 27.6, 172]), "12 log 0.06-172us": idx(np.geomspace(.06, 172, 12))}
print("\ndepth estimate 90% range (um), sphere library known shape on axis; '-' = not detected (3 sigma)")
for sg in (0.001, 0.003, 0.01):
    for nm, I in SETS.items():
        s = []
        for d, D in ((2, 5), (5, 10), (10, 10), (10, 20), (15, 20), (20, 20), (20, 30), (30, 30), (40, 30)):
            t = R[(d, D)][I]
            if t.max() < 3 * sg: s.append(f"{d}/{D}:-"); continue
            est = [par[np.argmin(((lib[:, I] - (t + rng.normal(0, sg, len(I)))) ** 2).sum(1)), 0] for _ in range(300)]
            a, b = np.percentile(est, [5, 95]); s.append(f"{d}/{D}:{a:.0f}-{b:.0f}")
        print(f"  sigma_r {sg*100:.1f}% {nm:22s}", " ".join(s))
