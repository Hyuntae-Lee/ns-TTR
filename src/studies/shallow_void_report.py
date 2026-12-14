"""Analysis of studies/shallow_void.py results: detection limits (Q1), localisation (Q2).  Prints tables only."""
import json, math, sys
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from shallow_void import TAUS, OUT, RR_10K, spheroid, SPOTS, SHAPES, DEPTHS_2D, EQ_DIAS_2D, DEPTHS_3D, DIAS_3D, RCS_3D  # noqa: E402

load = lambda n: [json.loads(l) for l in (OUT / n).read_text(encoding="utf-8").splitlines()]
T = TAUS <= 173e-6
CR = {"1e-5": 1e-5 / RR_10K, "1e-6": 1e-6 / RR_10K, "1%": .01, "2%": .02, "3%": .03}
L2 = {(o["spot"], o["shape"], o["depth"], o["deq"]): np.array(o["r"])[T] for o in load("lib2d.jsonl")}
L3 = {(o["spot"], o["depth"], o["deq"], o["rc"]): np.array(o["r"])[T] for o in load("lib3d.jsonl")}


def limit(m, D, c):
    m, D = np.array(m), np.array(D, float)
    if m[0] >= c: return f"<{D[0]:g}"
    if m[-1] < c: return f">{D[-1]:g}"
    i = int(np.argmax(m >= c)); lo = max(m[i-1], 1e-7)
    f = math.log(c / lo) / math.log(m[i] / lo)
    return f"{math.exp(math.log(D[i-1]) + f * math.log(D[i] / D[i-1])):.1f}"


def q1():
    print("== A limits (equal-volume sphere dia um)", CR)
    for s in SPOTS:
        for sh in SHAPES:
            for d in DEPTHS_2D:
                Ds = [q for q in EQ_DIAS_2D if (s, sh, d, q) in L2]
                print(s, sh, d, [limit([L2[s, sh, d, q].max() for q in Ds], Ds, c) for c in CR.values()])
    print("== B max r % (tau_half us) vs rc; on-axis 2-D x1.0 first")
    half = lambda r: (lambda i: TAUS[T][i] * 1e6)(int(np.argmax(r >= .5 * r.max())))
    for s in SPOTS:
        for d in DEPTHS_3D:
            for q in DIAS_3D:
                row = [f"{100*L2[s,'sphere',d,q].max():.2f}({half(L2[s,'sphere',d,q]):.2f})" if (s, 'sphere', d, q) in L2 else "-"]
                for rc in RCS_3D:
                    k = (s, d, q, rc)
                    row.append(f"{100*L3[k].max():.2f}({half(L3[k]):.2f})" if k in L3 else "-")
                if any(x != "-" for x in row[1:]): print(s, f"d{d} D{q}", row)
    print("== B limits 1e-5 / 1e-6 by rc")
    for s in SPOTS:
        for d in DEPTHS_3D:
            for rc in RCS_3D:
                Ds = [q for q in DIAS_3D if (s, d, q, rc) in L3]
                if len(Ds) > 1: print(s, d, rc, [limit([L3[s, d, q, rc].max() for q in Ds], Ds, CR[c]) for c in ("1e-5", "1e-6")], "Dmax", Ds[-1])
    print("== C multi max r %, tau_half")
    for o in sorted(load("multi.jsonl"), key=lambda o: (o["depth"], o["name"])):
        r = np.array(o["r"])[T]; print(o["depth"], o["name"], f"{100*r.max():.3f} {half(r):.2f} r17ns {100*r[0]:.4f}")


# ---- Q2 -------------------------------------------------------------------------------------------------
def library(gain=1.08):
    """log r on (log depth, log deq, rho) for spheres, spot 5/4; 2-D on-axis values scaled to the 3-D grid."""
    from scipy.interpolate import RegularGridInterpolator, interp1d
    nt = int(T.sum()); C = np.full((len(DEPTHS_3D), len(DIAS_3D), len(RCS_3D) + 1, nt), np.nan)
    rho = [0] + RCS_3D
    lg = lambda r: np.log(np.maximum(r, 1e-8))
    ld2 = np.log(EQ_DIAS_2D); dz = np.log(DEPTHS_2D)
    cube = np.array([[lg(L2["5/4", "sphere", d, q]) for q in EQ_DIAS_2D[:9]] for d in DEPTHS_2D])
    ax = RegularGridInterpolator((dz, ld2[:9]), cube)
    for i, d in enumerate(DEPTHS_3D):
        for j, q in enumerate(DIAS_3D):
            C[i, j, 0] = ax([[math.log(d), math.log(q)]])[0] + math.log(gain)
            for k, rc in enumerate(RCS_3D):
                if ("5/4", d, q, rc) in L3: C[i, j, k + 1] = lg(L3["5/4", d, q, rc])
            ok = ~np.isnan(C[i, j, :, 0])
            if not ok.all():
                C[i, j] = interp1d(np.array(rho)[ok], C[i, j][ok], axis=0, fill_value="extrapolate")(rho)
    return RegularGridInterpolator((np.log(DEPTHS_3D), np.log(DIAS_3D), rho), C, bounds_error=False, fill_value=None)


BEAMS = [(0., 0.), (15., 0.), (-15., 0.), (0., 15.), (0., -15.)]
ZONES = [0, 5, 10, 20, 40, 66]
zone = lambda d: int(np.searchsorted(ZONES, d, side="right") - 1)


def q2():
    lib = library()
    blind = {}
    for o in load("blind.jsonl"): blind.setdefault(o["id"], {})[tuple(o["beam"])] = o
    ids = sorted(blind)
    obs = {i: np.array([np.array(blind[i][b]["r"])[T] for b in BEAMS]) for i in ids}
    tr = {i: blind[i][BEAMS[0]]["voids"][0] for i in ids}
    print("== blind truth: shape deq depth rho | max r % centre, best of 5")
    for i in ids:
        v = tr[i]; print(i, v["shape"], v["deq"], v["depth"], f"{math.hypot(v['x'], v['y']):.1f}", f"{100*obs[i][0].max():.3f} {100*obs[i].max():.3f}")
    for c in ("1e-5", "1e-6"): print("detected", c, "centre", sum(obs[i][0].max() >= CR[c] for i in ids), "5 beams", sum(obs[i].max() >= CR[c] for i in ids))
    # parameter grid
    n = 60000; g = np.random.default_rng(3)
    dep = np.exp(g.uniform(np.log(1.5), np.log(60), n)); deq = np.exp(g.uniform(np.log(5), np.log(26), n))
    rc = 30 * np.sqrt(g.uniform(size=n)); th = g.uniform(0, 2 * np.pi, n); x, y = rc * np.cos(th), rc * np.sin(th)
    P = np.array([np.exp(np.minimum(lib(np.c_[np.log(dep), np.log(deq), np.hypot(x - b[0], y - b[1])]), 0)) for b in BEAMS]).astype(np.float32)
    tau = TAUS[T]; near = lambda us: int(np.argmin(abs(np.log(tau / (us * 1e-6)))))
    nine = [near(u) for u in (.01724, .06, .2, .6, 2, 6, 20, 60, 172)]
    sets = {"9": nine, "7": [nine[k] for k in (1, 2, 3, 4, 5, 6, 8)], "6": [near(u) for u in (.06, .3, 1.2, 6, 30, 172)],
            "5": [near(u) for u in (.06, .4, 3, 20, 172)], "4": [near(u) for u in (.1, 1, 10, 172)], "3": [near(u) for u in (.2, 4, 100)],
            "2": [near(u) for u in (1, 100)], "1": [near(172)], "all37": list(range(len(tau)))}
    sets["old5"] = [near(u) for u in (.01724, .431, 6.9, 172)]
    for q in range(9): sets[f"9-{q}"] = [k for j, k in enumerate(nine) if j != q]
    rng = np.random.default_rng(5)

    def est(i, I, beams, sg, model=.10, reps=5):
        o = obs[i][beams][:, I]; out = []
        for _ in range(reps):
            z = o + rng.normal(0, sg, o.shape); p = P[beams][:, :, I]
            s2 = sg ** 2 + (model * p) ** 2
            ll = (-.5 * (z[:, None] - p) ** 2 / s2 - .5 * np.log(s2)).sum((0, 2))
            w = np.exp(ll - ll.max()); w /= w.sum()
            k = np.argsort(dep); cw = np.cumsum(w[k]); lo, md, hi = (dep[k][min(np.searchsorted(cw, t), n - 1)] for t in (.05, .5, .95))
            zp = np.array([w[(dep >= ZONES[a]) & (dep < ZONES[a + 1])].sum() for a in range(5)])
            out.append((md, lo, hi, int(zp.argmax()), (w * x).sum(), (w * y).sum(), np.exp((w * np.log(deq)).sum()),
                        (w * np.hypot(dep, np.maximum(0, np.hypot(x, y) - deq / 2))).sum()))
        return out

    def score(I, beams, sg, verbose=False):
        zk, z1, err, cov, lat, vr, dist, nd = [], [], [], [], [], [], [], 0
        for i in ids:
            if obs[i][beams][:, I].max() < 3 * sg: continue
            nd += 1; v = tr[i]; e = est(i, I, beams, sg); zt = zone(v["depth"]); t_d = math.hypot(v["depth"], max(0, math.hypot(v["x"], v["y"]) - v["deq"] / 2))
            if verbose:
                m = e[0]; print(f"   {i:2d} {v['shape']:6s} deq {v['deq']:5.1f} d {v['depth']:5.1f} rho {math.hypot(v['x'],v['y']):4.1f} -> d {m[0]:5.1f} [{m[1]:.1f}-{m[2]:.1f}] deq {m[6]:.1f} latErr {math.hypot(m[4]-v['x'],m[5]-v['y']):.1f} distance {t_d:.1f}->{m[7]:.1f}")
            for m in e:
                zk.append(m[3] == zt); z1.append(abs(m[3] - zt) <= 1); err.append(abs(np.log2(m[0] / v["depth"])))
                cov.append(m[1] <= v["depth"] <= m[2]); lat.append(math.hypot(m[4] - v["x"], m[5] - v["y"])); vr.append(abs(np.log2(m[6] / v["deq"]))); dist.append(abs(np.log2(m[7] / t_d)))
        f = lambda a: 2 ** np.median(a)
        return f"detected {nd}/30 zone {100*np.mean(zk):.0f}% zone±1 {100*np.mean(z1):.0f}% depth x/{f(err):.2f} (80%: x/{2**np.percentile(err,80):.2f}) in90 {100*np.mean(cov):.0f}% lateral {np.median(lat):.1f} um deq x/{f(vr):.2f} nearest-distance x/{f(dist):.2f}(80%: {2**np.percentile(dist,80):.2f})"
    print("== Q2 9 widths")
    for sg in (.0007, .001, .003, .01):
        for nm, b in (("centre", [0]), ("3 beams", [0, 1, 3]), ("5 beams", [0, 1, 2, 3, 4])):
            print(f"sigma_r {100*sg:.2f}% {nm}:", score(nine, b, sg))
    print("== number of widths, sigma 0.1 %")
    for nm, I in sets.items():
        print(nm, "centre:", score(I, [0], .001)); print(nm, "5beams:", score(I, [0, 1, 2, 3, 4], .001))
    print("== verbose 5 beams 0.1 %"); score(nine, [0, 1, 2, 3, 4], .001, True)
    print("== verbose centre 0.1 %"); score(nine, [0], .001, True)


if __name__ == "__main__":
    q1(); q2()
