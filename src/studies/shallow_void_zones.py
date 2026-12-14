"""Six depth zones (0-2-5-10-20-40-65 um): depth / diameter resolution and zone hit rate, from the stored runs only."""
import math, sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from shallow_void_report import *  # noqa
from scipy.interpolate import RegularGridInterpolator
ZN = [0, 2, 5, 10, 20, 40, 66]
z_of = lambda d: int(np.searchsorted(ZN, d, side="right") - 1)
tau = TAUS[T]; nine = [int(np.argmin(abs(np.log(tau / (u * 1e-6))))) for u in (.01724, .06, .2, .6, 2, 6, 20, 60, 172)]
shp = list(SHAPES); lat = {s: SHAPES[s] ** (-1 / 3) for s in shp}; SG = .00067
g = np.random.default_rng(11); Q9 = EQ_DIAS_2D[:9]
def cube(spot, sh): return np.array([[np.log(np.maximum(L2[spot, sh, d, q], 1e-8)) if (spot, sh, d, q) in L2 else np.full(len(tau), np.nan) for q in Q9] for d in DEPTHS_2D])
AX = {(s, sh): RegularGridInterpolator((np.log(DEPTHS_2D), np.log(Q9)), cube(s, sh), bounds_error=False, fill_value=None) for s in SPOTS for sh in shp}
def wq(v, w, ps):
    k = np.argsort(v); c = np.cumsum(w[k]); c /= c[-1]; return [float(v[k][min(np.searchsorted(c, p), len(v) - 1)]) for p in ps]
print("== on-axis void, shape unknown: 90 % range of depth and lateral diameter, zone hit rate")
n = 80000; D = np.exp(g.uniform(0, np.log(60), n)); Q = np.exp(g.uniform(np.log(3), np.log(28), n))
for spot in SPOTS:
    P = np.concatenate([np.exp(AX[spot, s](np.c_[np.log(D), np.log(Q)]))[:, nine] for s in shp]); dd = np.tile(D, 3); ll_ = np.concatenate([Q * lat[s] for s in shp])
    ok = ~np.isnan(P).any(1); P, dd, ll_ = P[ok], dd[ok], ll_[ok]
    for d in (1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 60):
        for q in (5, 10, 14, 20, 28):
            if (spot, "sphere", d, q) not in L2: continue
            t = L2[spot, "sphere", d, q][nine]
            if t.max() < 3 * SG: print(spot, d, q, "not detected (3 sigma)"); continue
            A, hit = [], 0
            for _ in range(20):
                z = t + g.normal(0, SG, len(t)); s2 = SG ** 2 + (.03 * P) ** 2
                ll = (-.5 * (z - P) ** 2 / s2 - .5 * np.log(s2)).sum(1); w = np.exp(ll - ll.max())
                A.append(wq(dd, w, (.05, .5, .95)) + wq(ll_, w, (.05, .5, .95)))
                zp = [w[(dd >= a) & (dd < b)].sum() for a, b in zip(ZN, ZN[1:])]; hit += int(np.argmax(zp)) == z_of(d)
            m = np.median(A, 0); print(f"{spot} d{d} D{q}: depth {m[1]:.1f} [{m[0]:.1f}-{m[2]:.1f}]  dia {m[4]:.1f} [{m[3]:.1f}-{m[5]:.1f}]  zone hit {hit}/20")
print("== blind")
blind = {}
for o in load("blind.jsonl"): blind.setdefault(o["id"], {})[tuple(o["beam"])] = o
ids = sorted(blind); obs = {i: np.array([np.array(blind[i][b]["r"])[T] for b in BEAMS]) for i in ids}; tr = {i: blind[i][BEAMS[0]]["voids"][0] for i in ids}
n = 150000; lib = library(); dep = np.exp(g.uniform(np.log(1.2), np.log(62), n)); deq = np.exp(g.uniform(np.log(5), np.log(27), n))
rc = 30 * np.sqrt(g.uniform(size=n)); th = g.uniform(0, 2 * np.pi, n); x, y = rc * np.cos(th), rc * np.sin(th); si = g.integers(0, 3, n)
base = AX["5/4", "sphere"](np.c_[np.log(dep), np.log(deq)]); ratio = np.zeros((n, len(tau)))
for k, sh in enumerate(shp):
    v = AX["5/4", sh](np.c_[np.log(dep), np.log(deq)]) - base; v[np.isnan(v)] = 0; ratio[si == k] = np.clip(v[si == k], -3, 3)
P = np.array([np.exp(np.clip(lib(np.c_[np.log(dep), np.log(deq), np.hypot(x - b[0], y - b[1])]) + ratio, -30, 0))[:, nine] for b in BEAMS]).astype(np.float32)
ld = deq * np.array([lat[shp[k]] for k in si])
for nm, B in (("1 point", [0]), ("5 points", [0, 1, 2, 3, 4])):
    H = {}; De, Dd = [], []
    for i in ids:
        v = tr[i]; o = obs[i][B][:, nine]
        if o.max() < 3 * .0007: continue
        for _ in range(8):
            z = o + g.normal(0, SG, o.shape); p = P[B]; s2 = SG ** 2 + (.15 * p) ** 2
            ll = (-.5 * (z[:, None] - p) ** 2 / s2 - .5 * np.log(s2)).sum((0, 2)) / 3; w = np.exp(ll - ll.max())
            zp = [w[(dep >= a) & (dep < b)].sum() for a, b in zip(ZN, ZN[1:])]
            H.setdefault(z_of(v["depth"]), []).append((i, int(np.argmax(zp)))); De.append(abs(math.log2(wq(dep, w, (.5,))[0] / v["depth"]))); Dd.append(abs(math.log2(wq(ld, w, (.5,))[0] / spheroid(v)[0])))
    al = [(k, e) for k, L in H.items() for _, e in L]
    print(nm, "n", len({i for L in H.values() for i, _ in L}), f"hit6 {np.mean([k == e for k, e in al]):.2f} within1 {np.mean([abs(k - e) <= 1 for k, e in al]):.2f} depth x{2**np.median(De):.2f}/{2**np.percentile(De,80):.2f} lateral dia x{2**np.median(Dd):.2f}/{2**np.percentile(Dd,80):.2f}")
    for k in sorted(H): print("   zone", ZN[k], "-", ZN[k+1], "voids", len({i for i, _ in H[k]}), "of", sum(z_of(tr[i]["depth"]) == k for i in ids), f"hit {np.mean([e == k for _, e in H[k]]):.2f}", "estimates", np.bincount([e for _, e in H[k]], minlength=6).tolist())
print("== limits at zone depths, sphere (dia)")
for s in SPOTS:
    for d in DEPTHS_2D: print(s, d, {c: limit([L2[s, 'sphere', d, q].max() for q in EQ_DIAS_2D if (s, 'sphere', d, q) in L2], [q for q in EQ_DIAS_2D if (s, 'sphere', d, q) in L2], v) for c, v in CR.items()})
print("== smallest computed sphere, 2 um: max dR/R diff by depth", {(s, d): f"{L2[s,'sphere',d,2].max()*RR_10K:.1e}" for s in SPOTS for d in (1, 2, 3, 5)})
