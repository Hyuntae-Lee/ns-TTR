"""Q2 (localisation): shape-marginalised matching.  Off-axis flat / tall = off-axis sphere x on-axis shape ratio (approximation)."""
import math, numpy as np, sys
from scipy.interpolate import RegularGridInterpolator
from shallow_void_report import *  # noqa
tau = TAUS[T]; near = lambda us: int(np.argmin(abs(np.log(tau / (us * 1e-6)))))
W = {"9": [.01724, .06, .2, .6, 2, 6, 20, 60, 172], "7": [.06, .2, .6, 2, 6, 20, 172], "6": [.06, .3, 1.2, 6, 30, 172], "5": [.06, .4, 3, 20, 172],
     "4": [.1, 1, 10, 172], "3": [.2, 4, 100], "2": [1, 100], "1": [172], "report5": [.01724, .431, 6.9, 172]}
I = {k: [near(u) for u in v] for k, v in W.items()}; I["all"] = list(range(len(tau)))
half = lambda r: float(np.interp(0, [0], [0])) if r.max() <= 0 else tau[int(np.argmax(r >= .5 * r.max()))] * 1e6

print("== tau_half band -> depth range of every library case with max r >= limit (5/4)")
rows = [(half(r), d, 0, sh, q, r.max()) for (s, sh, d, q), r in L2.items() if s == "5/4" and q >= 4]
rows += [(half(r), d, rc, "sphere", q, r.max()) for (s, d, q, rc), r in L3.items() if s == "5/4"]
for lim in ("1e-5", "1e-6"):
    for a, b in ((0, .15), (.15, .5), (.5, 1.2), (1.2, 4), (4, 9), (9, 20), (20, 40), (40, 200)):
        s = [x for x in rows if a <= x[0] < b and x[5] >= CR[lim]]
        if s:
            on = sorted(x[1] for x in s if x[2] == 0); of = sorted(x[1] for x in s if x[2] > 0)
            nd = sorted(math.hypot(x[1], max(0, x[2] - x[4] / 2)) for x in s)
            print(lim, (a, b), "n", len(s), "on-axis depth", on[:1], on[-1:], "off-axis", of[:1], of[-1:], f"nearest {nd[0]:.0f}-{nd[-1]:.0f} (10-90 %: {np.percentile(nd,10):.0f}-{np.percentile(nd,90):.0f})")

g = np.random.default_rng(3)
shp = list(SHAPES); lgd, lgq = np.log(DEPTHS_2D), np.log(EQ_DIAS_2D[:9])
def cube(sh): return np.array([[np.log(np.maximum(L2["5/4", sh, d, q], 1e-8)) if ("5/4", sh, d, q) in L2 else np.full(len(tau), np.nan) for q in EQ_DIAS_2D[:9]] for d in DEPTHS_2D])
ax = {sh: RegularGridInterpolator((lgd, lgq), cube(sh), bounds_error=False, fill_value=None) for sh in shp}

print("== on-axis: depth 90 % range, sphere known / shape unknown (9 widths), noise sigma")
n = 40000; D = np.exp(g.uniform(0, np.log(60), n)); Q = np.exp(g.uniform(np.log(3), np.log(28), n))
A = {sh: np.exp(ax[sh](np.c_[np.log(D), np.log(Q)])) for sh in shp}
def wq(v, w, ps):
    k = np.argsort(v); c = np.cumsum(w[k]); c /= c[-1]; return [v[k][min(np.searchsorted(c, p), len(v) - 1)] for p in ps]
for sg in (.0007, .002, .007):
    for d, q in ((2, 5), (5, 7), (5, 14), (10, 10), (10, 20), (15, 20), (20, 20), (30, 20), (40, 28), (50, 28)):
        for true in ("sphere", "flat", "tall"):
            if ("5/4", true, d, q) not in L2: continue
            t = L2["5/4", true, d, q][I["9"]]
            if t.max() < 3 * sg: print(sg, d, q, true, "not detected"); continue
            out = []
            for lib in (["sphere"], shp):
                P = np.concatenate([A[s][:, I["9"]] for s in lib]); dd = np.tile(D, len(lib))
                los = []
                for _ in range(20):
                    z = t + g.normal(0, sg, len(t)); s2 = sg ** 2 + (.03 * P) ** 2
                    ll = (-.5 * (z - P) ** 2 / s2 - .5 * np.log(s2)).sum(1); ll[np.isnan(ll)] = -1e9
                    los.append(wq(dd, np.exp(ll - ll.max()), (.05, .5, .95)))
                m = np.median(los, 0); out.append(f"{m[1]:.1f} [{m[0]:.1f}-{m[2]:.1f}]")
            print(f"{100*sg:.2f}% d{d} D{q} {true}: sphere-lib {out[0]} | any-shape {out[1]}")

print("== blind, shape-marginalised")
blind = {}
for o in load("blind.jsonl"): blind.setdefault(o["id"], {})[tuple(o["beam"])] = o
ids = sorted(blind); obs = {i: np.array([np.array(blind[i][b]["r"])[T] for b in BEAMS]) for i in ids}
tr = {i: blind[i][BEAMS[0]]["voids"][0] for i in ids}
n = 150000; lib = library()
dep = np.exp(g.uniform(np.log(1.2), np.log(62), n)); deq = np.exp(g.uniform(np.log(5), np.log(27), n))
rc = 30 * np.sqrt(g.uniform(size=n)); th = g.uniform(0, 2 * np.pi, n); x, y = rc * np.cos(th), rc * np.sin(th); si = g.integers(0, 3, n)
base = ax["sphere"](np.c_[np.log(dep), np.log(deq)]); ratio = np.zeros((n, len(tau)))
for k, sh in enumerate(shp):
    m = si == k; v = ax[sh](np.c_[np.log(dep), np.log(deq)]) - base; v[np.isnan(v)] = 0; ratio[m] = np.clip(v[m], -3, 3)
P = np.array([np.exp(np.clip(lib(np.c_[np.log(dep), np.log(deq), np.hypot(x - b[0], y - b[1])]) + ratio, -30, 0)) for b in BEAMS]).astype(np.float32)
near_d = np.hypot(dep, np.maximum(0, rc - deq / 2))
def fit(i, idx, beams, sg, model, z=None):
    o = obs[i][beams][:, idx]; z = o + g.normal(0, sg, o.shape); p = P[beams][:, :, idx]; s2 = sg ** 2 + (model * p) ** 2
    # widths of one beam share their model error: divide the log likelihood by sqrt(number of widths)
    ll = (-.5 * (z[:, None] - p) ** 2 / s2 - .5 * np.log(s2)).sum((0, 2)) / math.sqrt(len(idx))
    w = np.exp(ll - ll.max()); w /= w.sum()
    return dict(d=wq(dep, w, (.05, .5, .95)), near=wq(near_d, w, (.05, .5, .95)), q=wq(deq, w, (.05, .5, .95)), x=(w * x).sum(), y=(w * y).sum(),
                z=[w[(dep >= ZONES[a]) & (dep < ZONES[a + 1])].sum() for a in range(5)], z3=[w[(dep >= a) & (dep < b)].sum() for a, b in ((0, 8), (8, 20), (20, 99))], s=[w[si == k].sum() for k in range(3)])
def run(name, idx, beams, sg, model=.15, reps=4, verbose=False, sel=None):
    a = dict(z=[], z1=[], z3=[], d=[], nr=[], q=[], lat=[], c=[], sh=[], cn=[]); nd = 0
    for i in ids:
        v = tr[i]
        if sel and not sel(v): continue
        if obs[i][beams][:, idx].max() < max(3 * sg, 0): continue
        nd += 1; rho = math.hypot(v["x"], v["y"]); nt = math.hypot(v["depth"], max(0, rho - v["deq"] / 2))
        for rep in range(reps):
            e = fit(i, idx, beams, sg, model)
            if verbose and rep == 0: print(f"  {i} {v['shape']} D{v['deq']} d{v['depth']} rho{rho:.0f} -> d {e['d'][1]:.1f} [{e['d'][0]:.1f}-{e['d'][2]:.1f}] near {nt:.0f}->{e['near'][1]:.0f} D {e['q'][1]:.1f} lat {math.hypot(e['x']-v['x'],e['y']-v['y']):.1f}")
            zt = zone(v["depth"]); a["z"].append(np.argmax(e["z"]) == zt); a["z1"].append(abs(np.argmax(e["z"]) - zt) <= 1)
            a["z3"].append(np.argmax(e["z3"]) == (0 if v["depth"] < 8 else 1 if v["depth"] < 20 else 2))
            a["d"].append(abs(math.log2(e["d"][1] / v["depth"]))); a["nr"].append(abs(math.log2(e["near"][1] / nt))); a["q"].append(abs(math.log2(e["q"][1] / v["deq"])))
            a["lat"].append(math.hypot(e["x"] - v["x"], e["y"] - v["y"])); a["c"].append(e["d"][0] <= v["depth"] <= e["d"][2]); a["sh"].append(shp[int(np.argmax(e["s"]))] == v["shape"])
    p = lambda k, q: 2 ** np.percentile(a[k], q)
    if nd: print(f"{name}: n {nd} | zone5 {100*np.mean(a['z']):.0f}% (±1 {100*np.mean(a['z1']):.0f}%) zone3 {100*np.mean(a['z3']):.0f}% | depth x{p('d',50):.2f}/{p('d',80):.2f} in90 {100*np.mean(a['c']):.0f}% | nearest x{p('nr',50):.2f}/{p('nr',80):.2f} | D x{p('q',50):.2f}/{p('q',80):.2f} | lat {np.median(a['lat']):.1f}/{np.percentile(a['lat'],80):.1f} shape {100*np.mean(a['sh']):.0f}%", flush=True)
B5, B3, B1 = [0, 1, 2, 3, 4], [0, 1, 3], [0]
for sg in (.0007, .002):
    for nm, b in (("1 beam", B1), ("3 beams", B3), ("5 beams", B5)): run(f"9 widths sg {100*sg:.2f}% {nm}", I["9"], b, sg)
run("5 beams spheres", I["9"], B5, .0007, sel=lambda v: v["shape"] == "sphere"); run("5 beams flat", I["9"], B5, .0007, sel=lambda v: v["shape"] == "flat"); run("5 beams tall", I["9"], B5, .0007, sel=lambda v: v["shape"] == "tall")
for k in ("all", "9", "7", "6", "5", "4", "3", "2", "1", "report5"):
    for nm, b in (("1 beam", B1), ("5 beams", B5)): run(f"widths {k} {nm} sg .07%", I[k], b, .0007)
run("verbose 5", I["9"], B5, .0007, verbose=True, reps=1); run("verbose 1", I["9"], B1, .0007, verbose=True, reps=1)
