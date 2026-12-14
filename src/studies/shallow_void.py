"""Shallow-void study (voids starting within 65 um of a face, reflection only): docs/shallow-void-study-plan.md.

A CW step response gives the reflection peak of any pulse width (pulse_from_step), so every run yields a whole curve
r(tau) = peak(void) / peak(baseline) - 1.  With the baseline peak scaled to 10 K the dR/R difference is |c_tr| 10 K r.

    .venv\\Scripts\\python.exe studies\\shallow_void.py --lib2d       # stage 1: on-axis voids, 2-D
    .venv\\Scripts\\python.exe studies\\shallow_void.py --lib3d       # stage 2: voids off the beam axis, 3-D
    .venv\\Scripts\\python.exe studies\\shallow_void.py --converge    # grid check of stage 1
Runs are cached one line per case in results/shallow_void/*.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402

SRC = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path[:0] = [str(SRC), str(SRC / "studies")]

import ct_vias_dual_pulse as D  # noqa: E402
from ttr_sim import VoidSpec  # noqa: E402
from ttr_sim.materials import AIR, COPPER  # noqa: E402
from ttr_sim.solver import baseline_config  # noqa: E402
from ttr_sim.transmission import cw_config, pulse_from_step, run_step_response  # noqa: E402

OUT = SRC / "results" / "shallow_void"
UM = 1e-6
TAUS = np.unique(np.append(np.geomspace(17.2413793e-9, 172.413793e-6, 37), 345e-6))   # s, 9 per decade (+ 345 us)
RR_10K = abs(D.C_TR) * D.DT_ALLOWED            # |dR/R| of the 10 K baseline peak
SPOTS = {"5/4": (5.0, 4.0), "20/10": (20.0, 10.0)}
SHAPES = {"sphere": 1.0, "flat": 0.25, "tall": 4.0}      # thickness / diameter
DEPTHS_2D = [1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 60]
EQ_DIAS_2D = [2, 3, 4, 5, 7, 10, 14, 20, 28, 40]         # diameter of the sphere of equal volume, um
DEPTHS_3D, DIAS_3D, RCS_3D = [2, 5, 10, 20, 30, 45], [5, 10, 15, 20], [5, 10, 15, 20, 28]


def ratio_curve(tb, Sb, tv, Sv, taus=TAUS) -> list:
    return [float(np.max(pulse_from_step(tv, Sv, x)[1]) / np.max(pulse_from_step(tb, Sb, x)[1]) - 1.0) for x in taus]


def case_config(c: dict):
    """Spheroid void of equal-volume diameter c['deq'] (um) and aspect thickness / diameter."""
    a = SHAPES[c["shape"]]
    dia = c["deq"] * a ** (-1.0 / 3.0)
    thick = a * dia
    dim3 = c["rc"] > 0
    if c.get("fine"):                           # micro voids: the surface layer itself resolves the void thickness
        c = dict(c, dz=min(dia, thick) / c["fine"], cells=c["fine"])
    dz = c.get("dz") or (2.0 if dim3 else float(np.clip(min(dia, thick) / 20.0, 0.15, 0.5)))
    pump, probe = SPOTS[c["spot"]]
    v = VoidSpec(enabled=True, depth=c["depth"] * UM, thickness=thick * UM, r_center=c["rc"] * UM, r_half=dia / 2 * UM,
                 k=D.K_VOID, rho_cp=AIR.rho_cp, shape="ellipse")
    cfg = cw_config(power=1.0, void=v, dt_growth=1.12 if dim3 else 1.08, fo=1e-9 * COPPER.alpha / (dz * UM) ** 2,
                    reflectivity=D.REFL, L=500 * UM, R_cu=40 * UM, pump_radius=pump * UM, probe_w=probe * UM, t_end=0.5e-3,
                    dz=dz * UM, dz_surface=min(0.25, dz) * UM, dr=(1.0 if dim3 else min(0.5, max(dz, 0.25))) * UM, far_layer=2 * UM,
                    surface_layer=2 * UM, copper=COPPER, silica=D.GLASS, beam="gaussian", c_tr=D.C_TR,
                    void_cells=c.get("cells", 8 if dim3 else 16))
    return cfg, dia, thick


def key(c: dict) -> str:
    return json.dumps({k: c[k] for k in sorted(c) if k not in ("r", "dia", "thick", "wall", "error")})


def spheroid(v: dict) -> tuple[float, float]:
    """(diameter, thickness) in um of the void dict v (deq + shape)."""
    a = SHAPES[v["shape"]]
    dia = v["deq"] * a ** (-1.0 / 3.0)
    return dia, a * dia


def voids_config(c: dict):
    """Any list of voids c['voids'] (x, y, depth, deq, shape [, box] in um, rod coordinates) seen by a beam at
    c['beam'] = (x, y).  The beam stays on the grid axis and the rod is displaced along x (Geometry.rod_offset)."""
    bx, by = c.get("beam", (0.0, 0.0))
    off = math.hypot(bx, by)
    ang = math.atan2(-by, -bx) if off else 0.0               # direction beam -> rod centre, turned onto +x
    specs, dzs = [], []
    for v in c["voids"]:
        dia, thick = spheroid(v)
        if v.get("box"):
            dia, thick = v["deq"], v["thick"]
        X, Y = v["x"] - bx, v["y"] - by
        x, y = X * math.cos(ang) + Y * math.sin(ang), -X * math.sin(ang) + Y * math.cos(ang)
        rc = math.hypot(x, y)
        specs.append(VoidSpec(enabled=True, depth=v["depth"] * UM, thickness=thick * UM, r_center=(rc if rc > 1e-6 else 0.0) * UM,
                              theta=math.atan2(y, x) if rc > 1e-6 else 0.0, r_half=dia / 2 * UM, k=D.K_VOID,
                              rho_cp=AIR.rho_cp, shape="box" if v.get("box") else "ellipse"))
        dzs.append(min(dia, thick))
    dim3 = off > 0 or any(v.r_center > 0 for v in specs)
    cfg, _, _ = case_config(dict(spot=c["spot"], shape="sphere", depth=10, deq=10, rc=1 if dim3 else 0,
                                 dz=2.0 if dim3 else float(np.clip(min(dzs) / 20.0, 0.15, 0.5))))
    cfg = replace(cfg, void=specs[0], extra_voids=tuple(specs[1:]))
    if off:
        cfg = replace(cfg, geometry=replace(cfg.geometry, R_cu=(40.0 + off) * UM, rod_offset=off * UM),
                      numerics=replace(cfg.numerics, theta_max=math.pi / 24))
    return cfg


def filled(cfg):
    """Baseline on the void run's own grid: the voids kept in place but made of copper (buried voids only)."""
    cu = lambda v: replace(v, k=COPPER.k, rho_cp=COPPER.rho_cp)
    return replace(cfg, void=cu(cfg.void), extra_voids=tuple(cu(v) for v in cfg.extra_voids))


def run_case(c: dict) -> dict:
    t0 = time.time()
    try:
        if "voids" in c:
            cfg, extra = voids_config(c), {}
            base = filled(cfg) if cfg.geometry.rod_offset else baseline_config(cfg)
        else:
            cfg, dia, thick = case_config(c)
            base, extra = baseline_config(cfg), dict(dia=dia, thick=thick)
        b, v = (run_step_response(x, store_fields=False) for x in (base, cfg))
        return dict(c, **extra, r=ratio_curve(b.t, b.dT_pump, v.t, v.dT_pump), wall=time.time() - t0)
    except Exception as e:                       # one failing case must not stop the batch
        return dict(c, error=f"{type(e).__name__}: {e}")


def fits(c: dict) -> bool:
    if "voids" in c:
        return True
    _, dia, thick = case_config(c)
    return dia / 2 + c["rc"] <= 38.0


def batch(cases: list[dict], path: Path, workers: int):
    OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        done = {key(x) for x in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if "error" not in x}
    todo = [c for c in cases if fits(c) and key(c) not in done]
    print(f"{path.name}: {len(cases)} cases, {len(todo)} to run", flush=True)
    t0, bad = time.time(), 0
    with ProcessPoolExecutor(workers) as ex, open(path, "a", encoding="utf-8") as fh:
        for n, f in enumerate(as_completed([ex.submit(run_case, c) for c in todo]), 1):
            r = f.result()
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if "error" in r:
                bad += 1
                print("FAILED", key(r), r["error"], flush=True)
            if n % 20 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  {(time.time() - t0) / 60:.1f} min, {bad} failed", flush=True)


def cases_2d():
    return [dict(spot=s, shape=sh, depth=d, deq=q, rc=0) for s in SPOTS for sh in SHAPES for d in DEPTHS_2D for q in EQ_DIAS_2D]


def cases_3d():
    out = [dict(spot="5/4", shape="sphere", depth=d, deq=q, rc=r) for d in DEPTHS_3D for q in DIAS_3D for r in RCS_3D]
    out += [dict(spot="20/10", shape="sphere", depth=d, deq=q, rc=r) for d in (5, 10, 20, 30) for q in (10, 20) for r in RCS_3D]
    return out


def _ring(n, rc, deq, depth, centre=False):
    out = [dict(x=0.0, y=0.0, depth=depth, deq=deq, shape="sphere")] if centre else []
    return out + [dict(x=rc * math.cos(2 * math.pi * i / n), y=rc * math.sin(2 * math.pi * i / n), depth=depth, deq=deq,
                       shape="sphere") for i in range(n)]


def cases_multi():
    """Several voids.  one / three / seven / seven-wide share the volume of a 20 um sphere."""
    out, q3, q7 = [], 20 / 3 ** (1 / 3), 20 / 7 ** (1 / 3)
    for d in (5, 10, 20, 30):
        sets = {"one20": _ring(0, 0, 20, d, True), "three": _ring(3, 10, q3, d), "seven": _ring(6, 13, q7, d, True),
                "seven_wide": _ring(6, 26, q7, d, True), "pair14": _ring(2, 9, 14, d),
                "stack10+20": [dict(x=0.0, y=0.0, depth=z, deq=q, shape="sphere") for z, q in ((d, 10), (d + 15, 20))],
                "stack_top": _ring(0, 0, 10, d, True), "stack_low": _ring(0, 0, 20, d + 15, True)}
        out += [dict(name=n, spot="5/4", depth=d, voids=v) for n, v in sets.items()]
    return out


def cases_open():
    """Open at the surface: cylinder, depth = half its diameter."""
    return [dict(name="open", spot=s, voids=[dict(x=0.0, y=0.0, depth=0.0, deq=q, thick=q / 2, box=True, shape="sphere")])
            for s in SPOTS for q in (2, 5, 10, 20)]


BEAMS = [(0.0, 0.0), (15.0, 0.0), (-15.0, 0.0), (0.0, 15.0), (0.0, -15.0)]


def cases_blind(n: int = 30, seed: int = 20261210):
    rng, out = np.random.default_rng(seed), []
    while len({c["id"] for c in out}) < n:
        shape = str(rng.choice(list(SHAPES)))
        v = dict(shape=shape, deq=round(float(np.exp(rng.uniform(np.log(6), np.log(25)))), 2),
                 depth=round(float(np.exp(rng.uniform(np.log(1.5), np.log(40)))), 2))
        rc, th = 25 * math.sqrt(rng.uniform()), rng.uniform(0, 2 * math.pi)
        dia, thick = spheroid(v)
        if rc + dia / 2 > 38 or v["depth"] > 65:
            continue
        v.update(x=round(rc * math.cos(th), 2), y=round(rc * math.sin(th), 2))
        i = len({c["id"] for c in out})
        out += [dict(id=i, spot="5/4", beam=list(b), voids=[v]) for b in BEAMS]
    return out


TINY_DEPTHS, TINY_DIAS = [0.2, 0.5, 1, 2, 3, 5], [0.2, 0.3, 0.5, 0.7, 1.0, 1.4]


def cases_tiny2d():
    """Micro voids (0.2-1.4 um) near the surface, on the beam axis."""
    return [dict(spot=s, shape=sh, depth=d, deq=q, rc=0, fine=16) for s in SPOTS for sh in SHAPES for d in TINY_DEPTHS for q in TINY_DIAS]


# on-axis signal >= 0.8e-6 in dR/R (tiny2d): the only micro voids that can reach 1e-6 off the axis, where the signal is smaller
TINY_SEEN = {"5/4": [(0.2, 0.3), (0.2, 0.5), (0.2, 0.7), (0.2, 1.0), (0.2, 1.4), (0.5, 0.3), (0.5, 0.5), (0.5, 0.7), (0.5, 1.0),
                     (0.5, 1.4), (1, 0.5), (1, 0.7), (1, 1.0), (1, 1.4), (2, 0.7), (2, 1.0), (2, 1.4), (3, 1.0), (3, 1.4), (5, 1.4)],
             "20/10": [(0.2, 0.5), (0.2, 0.7), (0.2, 1.0), (0.2, 1.4), (0.5, 0.7), (0.5, 1.0), (0.5, 1.4), (1, 1.0), (1, 1.4),
                       (2, 1.0), (2, 1.4), (3, 1.4)]}
TINY_RCS = {"5/4": [2, 4, 6, 8], "20/10": [5, 10, 15, 20]}


def cases_tiny3d():
    out = [dict(spot=s, shape="sphere", depth=d, deq=q, rc=rc, fine=4) for s in SPOTS for rc in TINY_RCS[s] for d, q in TINY_SEEN[s]]
    # excluded voids, run to check that the signal does fall off the axis
    return [dict(spot="5/4", shape="sphere", depth=d, deq=q, rc=rc, fine=4) for d, q, rc in ((1, 0.3, 2), (2, 0.5, 2), (2, 0.5, 4), (1, 1.0, 1))] + out


def cases_shallowcheck():
    """lib2d cases inside the 0.25 um surface layer, on a grid that resolves them there too."""
    return [dict(spot="5/4", shape=sh, depth=d, deq=q, rc=0, fine=16) for sh in SHAPES for d in (1, 2) for q in (2, 3, 5)]


def cases_check():
    """Beam-offset check: the same void and rod, beam above the void / on the rod axis / a tiny offset."""
    v = [dict(x=15.0, y=0.0, depth=5, deq=15, shape="sphere")]
    w = [dict(x=0.0, y=0.0, depth=5, deq=15, shape="sphere")]
    return [dict(spot="5/4", beam=list(b), voids=x) for x, b in ((v, (0., 0.)), (v, (.01, 0.)), (v, (15., 0.)), (v, (0., 15.)),
                                                                (v, (-15., 0.)), (w, (0., 0.)), (w, (.01, 0.)))]


def cases_converge():
    out = []
    for d, q in ((2, 3), (5, 5), (10, 10), (20, 20), (40, 28)):
        out += [dict(spot="5/4", shape="sphere", depth=d, deq=q, rc=0, dz=dz, cells=cl) for dz, cl in ((1.0, 8), (0.5, 16), (0.25, 32))]
        out.append(dict(spot="5/4", shape="sphere", depth=d, deq=q, rc=0))
    return out


def main():
    ap = argparse.ArgumentParser()
    for f in ("lib2d", "lib3d", "converge", "multi", "open", "blind", "check", "tiny2d", "tiny3d", "shallowcheck"):
        ap.add_argument("--" + f, action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.converge:
        batch(cases_converge(), OUT / "converge.jsonl", a.workers)
    if a.lib2d:
        batch(cases_2d(), OUT / "lib2d.jsonl", a.workers)
    if a.lib3d:
        batch(cases_3d(), OUT / "lib3d.jsonl", a.workers)
    if a.multi:
        batch(cases_multi(), OUT / "multi.jsonl", a.workers)
    if a.open:
        batch(cases_open(), OUT / "open.jsonl", a.workers)
    if a.blind:
        batch(cases_blind(), OUT / "blind.jsonl", a.workers)
    if a.shallowcheck:
        batch(cases_shallowcheck(), OUT / "shallowcheck.jsonl", a.workers)
    if a.tiny3d:
        batch(cases_tiny3d(), OUT / "tiny3d.jsonl", a.workers)
    if a.tiny2d:
        batch(cases_tiny2d(), OUT / "tiny2d.jsonl", a.workers)
    if a.check:
        batch(cases_check(), OUT / "check.jsonl", a.workers)


if __name__ == "__main__":
    main()
