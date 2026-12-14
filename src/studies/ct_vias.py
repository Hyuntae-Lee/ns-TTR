"""CT vias: the ns-TTR response of real TGV vias from their segmented CT volumes (voxel material).

Data: results of the CT segmentation in 'CT 데이터 - voxels_ml_cu_r1/<sample>/<via>.npz' (labels (z, y, x):
0 glass, 1 copper, 2 void; spacing_m).  The pump face is the last CT slice (z_CT = 500 um), so the stack is
flipped (ttr_sim.voxels.VoxelMaterial.from_npz(pump_at_end=True)).

Each via is run twice in 3-D with the material taken voxel by voxel (ttr_sim.voxels): as it is, and with its
voids filled with copper (the baseline of the void signal).  A third, cheap 2-D run of the ideal cylinder
(R = 40 um, no void) gives the reference a measurement would be compared with.  The real copper cross-section
(tapered, non-circular) is kept.

Measurement conditions: results/ct_vias/conditions.json if present (keys below), otherwise the conditions of the
multi-void study (40~100 um preset: tau_p 27.6 us, GUI default energy, pump 10 um / probe 5 um, window 1 ms).
    {"tau_p_us": 27.6, "profile": "square", "energy_nJ": 90, "pump_w_um": 10, "beam": "gaussian",
     "probe_w_um": 5, "reflectivity": 0.6, "c_tr": -1.5e-4, "window_us": 1000, "dt_growth_pct": 5,
     "ox_nm": 5, "ox_k": 4.5, "pad_um": 200, "pad_k": 62.5, "bottom_enabled": true}

Outputs (results/ct_vias): summary/vias.csv + vias.json (components of all vias), cases/<id>.json|npz,
figs/<id>.png (same per-case figure as the multi-void study: MAP with the equivalent-spheroid outlines,
plan view, signal charts, metrics), run.log.
Run from the src directory:
    .venv\\Scripts\\python.exe studies\\ct_vias.py --convert            # components / geometry of all vias
    .venv\\Scripts\\python.exe studies\\ct_vias.py --only 144619/r1c4,144619/r1c3 --workers 2
    .venv\\Scripts\\python.exe studies\\ct_vias.py --workers 4           # all vias (finished ones are skipped)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np  # noqa: E402

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "studies"))

import multi_void as mv  # noqa: E402
from detection_map import CRITERIA_DEFAULT, UM, judge, make_config  # noqa: E402
from ttr_sim import BottomStack, Geometry, Laser, Numerics, VoidSpec  # noqa: E402
from ttr_sim.materials import AIR, COPPER, COPPER_C_TR_PROBE  # noqa: E402
from ttr_sim.presets import D_TH_PRESET  # noqa: E402
from ttr_sim.solver import run_simulation  # noqa: E402
from ttr_sim.solver3d import count_unknowns, fit_resolution  # noqa: E402
from ttr_sim.validation import analytic_comparison, run_pair  # noqa: E402
from ttr_sim.voxels import VoxelMaterial  # noqa: E402

CT_DIR = SRC.parent / "CT 데이터 - voxels_ml_cu_r1"
OUT = SRC / "results" / "ct_vias"
CASES_DIR, FIG_DIR, SUM_DIR, LOG = OUT / "cases", OUT / "figs", OUT / "summary", OUT / "run.log"
mv.CASES_DIR, mv.FIG_DIR, mv.LOG = CASES_DIR, FIG_DIR, LOG
K_VOID = 0.026


def via_files() -> list[Path]:
    return sorted(CT_DIR.glob("*/*.npz"))


def via_id(path: Path) -> str:
    return f"{path.parent.name}_{path.stem}"


def load_via(path: Path) -> VoxelMaterial:
    return VoxelMaterial.from_npz(path, pump_at_end=True)


# ----------------------------------------------------------------------------- conditions
def conditions() -> dict:
    p = OUT / "conditions.json"
    base = dict(tau_p_us=None, profile="square", energy_nJ=None, pump_w_um=10.0, beam="gaussian", probe_w_um=5.0,
                reflectivity=None, c_tr=COPPER_C_TR_PROBE, window_us=1000.0, dt_growth_pct=5.0,
                ox_nm=5.0, ox_k=4.5, pad_um=200.0, pad_k=62.5, bottom_enabled=True, source="multi_void study defaults")
    if p.exists():
        base.update(json.loads(p.read_text(encoding="utf-8")))
        base["source"] = str(p)
    return base


def build_cfg(vx: VoxelMaterial, cond: dict | None = None):
    cond = cond or conditions()
    _, cfg = make_config(mv.BASE_DEPTH, mv.RH, mv.TH)        # study defaults: preset 40~100 um, GUI energy, beam, bottom
    la, nu = cfg.laser, cfg.numerics
    tau_p = cond["tau_p_us"] * 1e-6 if cond["tau_p_us"] else la.tau_p
    dz = math.sqrt(D_TH_PRESET * tau_p) / 10.0 if cond["tau_p_us"] else nu.dz
    la = replace(la, tau_p=tau_p, profile=cond["profile"], energy=(cond["energy_nJ"] * 1e-9 if cond["energy_nJ"] else la.energy),
                 w=cond["pump_w_um"] * UM, beam=cond["beam"], probe_w=cond["probe_w_um"] * UM,
                 reflectivity=(cond["reflectivity"] if cond["reflectivity"] is not None else la.reflectivity), c_tr=cond["c_tr"])
    nu = replace(nu, dz=dz, t_end_mode="absolute", t_end_abs=cond["window_us"] * 1e-6, dt_growth=1.0 + cond["dt_growth_pct"] / 100.0,
                 n_snapshots=24)
    bottom = BottomStack(enabled=bool(cond["bottom_enabled"]), oxide_thickness=cond["ox_nm"] * 1e-9, oxide_k=cond["ox_k"],
                         pad_thickness=cond["pad_um"] * UM, pad_k=cond["pad_k"])
    # the rod radius of the model is the largest footprint radius plus a margin: the real wall lies inside it
    # and is taken from the voxels; cells between the wall and R_cu are glass
    R_cu = float(vx.footprint_radius().max()) + 1.5e-6
    geometry = Geometry(R_cu=R_cu, L=float(vx.length))
    template = VoidSpec(enabled=True, k=K_VOID, rho_cp=AIR.rho_cp, shape="ellipse")
    prim, extra = vx.zoning_voids(template, nu.void_cells)
    cfg = replace(cfg, geometry=geometry, laser=la, numerics=nu, bottom=bottom, void=prim, extra_voids=extra, voxel=vx)
    return fit_resolution(cfg)


def ideal_cfg(cfg):
    """The ideal 40 um cylinder without voids under the same conditions (2-D)."""
    return replace(cfg, geometry=replace(cfg.geometry, R_cu=40e-6), voxel=None,
                   void=replace(cfg.void, enabled=False), extra_voids=())


# ----------------------------------------------------------------------------- conversion
def convert_all() -> list[dict]:
    SUM_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in via_files():
        vx = load_via(p)
        s = vx.summary()
        s["id"] = via_id(p)
        comps = s["components"]
        big = [c for c in comps if c["volume_um3"] >= vx.min_component_volume * 1e18]
        s.update(n_zoned=len(big), largest_um3=comps[0]["volume_um3"] if comps else 0.0,
                 largest_eq_diam_um=comps[0]["eq_diameter_um"] if comps else 0.0,
                 shallowest_zoned_depth_um=min((c["depth_um"] for c in big), default=float("nan")),
                 void_fraction_pct=100.0 * s["void_volume_um3"] / (s["copper_volume_um3"] + s["void_volume_um3"]),
                 any_touches_pump_face=any(c["touches_pump_face"] for c in comps))
        rows.append(s)
        print(f"{s['id']:16s} comps {s['n_components']:3d} zoned {s['n_zoned']:3d} void {s['void_fraction_pct']:.3f} %  largest {s['largest_eq_diam_um']:5.1f} um  "
              f"shallowest {s['shallowest_zoned_depth_um']:6.1f} um  wall R {s['wall_radius_um']['min']:.1f}..{s['wall_radius_um']['max']:.1f} um  "
              f"pump-face Cu {s['pump_face_copper_fraction'] * 100:.0f} %", flush=True)
    (SUM_DIR / "vias.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    cols = ["id", "n_components", "n_zoned", "void_fraction_pct", "void_volume_um3", "largest_um3", "largest_eq_diam_um",
            "shallowest_zoned_depth_um", "any_touches_pump_face", "pump_face_copper_fraction", "length_um"]
    with open(SUM_DIR / "vias.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(cols + ["wall_R_min_um", "wall_R_max_um", "wall_R_mean_um", "wall_R_pump_um"])
        for s in rows:
            w.writerow([s[c] for c in cols] + [s["wall_radius_um"][k] for k in ("min", "max", "mean", "pump_face")])
    return rows


# ----------------------------------------------------------------------------- one via
def case_dict(vx: VoxelMaterial, cid: str) -> dict:
    comps = [c for c in vx.components() if c.volume >= vx.min_component_volume]
    voids = [dict(depth=(c.z_center - 0.5 * c.thickness) / UM, rh=c.r_half / UM, thick=c.thickness / UM, rc=c.r_center / UM,
                  theta=math.degrees(c.theta)) for c in comps]
    frac = 100.0 * sum(c.volume for c in vx.components()) / max(1e-30, (vx.labels == 1).sum() * np.prod(vx.spacing))
    return dict(id=cid, series="CT", label=f"{vx.name}: void {len(vx.components())}개 (zoned {len(comps)}), 부피비 {frac:.3f} %", voids=voids)


def run_via(path: Path) -> dict:
    cid = via_id(path)
    jpath = CASES_DIR / f"{cid}.json"
    if jpath.exists():
        return json.loads(jpath.read_text(encoding="utf-8"))
    t0 = time.time()
    vx = load_via(path)
    cfg = build_cfg(vx)
    case = case_dict(vx, cid)
    nc, nth, N = count_unknowns(cfg)
    print(f"  {cid}: N = {N:,} ({nc} x {nth}), {len(case['voids'])} zoned voids, R_cu {cfg.geometry.R_cu * 1e6:.1f} um", flush=True)
    base, void, sig = run_pair(cfg, store_fields=True)
    ideal = run_simulation(ideal_cfg(cfg), store_fields=False)
    ana = analytic_comparison(ideal)
    t = void.times
    dT_b = np.interp(t, base.times, base.dT_probe)
    dT_i = np.interp(t, ideal.times, ideal.dT_probe)
    contrast = sig["contrast"]
    i_c = int(np.argmax(np.abs(contrast)))
    comps = vx.components()
    row = dict(
        id=cid, series="CT", label=case["label"], n_voids=len(case["voids"]), n_components=len(comps),
        depth_min_um=min((v["depth"] for v in case["voids"]), default=float("nan")),
        depth_max_um=max((v["depth"] + v["thick"] for v in case["voids"]), default=float("nan")),
        blocked_area_frac=float(sum(math.pi * v["rh"] ** 2 for v in case["voids"]) / (math.pi * 40.0 ** 2)),
        void_volume_um3=float(sum(c.volume for c in comps) * 1e18),
        R_cu_um=cfg.geometry.R_cu * 1e6, wall_radius_um=vx.summary()["wall_radius_um"],
        tau_p_s=cfg.laser.tau_p, energy_J=cfg.laser.energy, window_s=cfg.t_end, conditions=conditions(),
        dT_base_max_K=sig["peak_rise_base"], t_base_peak_s=float(base.times[int(np.argmax(base.dT_probe))]),
        dT_ideal_max_K=float(ideal.dT_probe.max()),
        void_minus_base_K=sig["peak_dT"], t_peak_s=sig["t_peak"], ratio=sig["contrast_at_peak"],
        base_at_peak_K=float(np.interp(sig["t_peak"], t, dT_b)), dRR_diff=COPPER_C_TR_PROBE * sig["peak_dT"],
        contrast_max=float(contrast[i_c]), t_contrast_max_s=float(t[i_c]), dT_at_contrast_max_K=float(sig["dT"][i_c]),
        via_minus_ideal_peak_K=float((void.dT_probe - dT_i)[int(np.argmax(np.abs(void.dT_probe - dT_i)))]),
        filled_minus_ideal_peak_K=float((dT_b - dT_i)[int(np.argmax(np.abs(dT_b - dT_i)))]),
        peak_at_window_end=bool(sig["t_peak"] >= 0.98 * cfg.t_end),
        is_3d=True, full_circle=True, n_unknowns=int(N), n_theta=int(void.n_theta), void_cells=int(cfg.numerics.void_cells),
        n_steps=int(len(t) - 1), solver=str(void.diagnostics.get("solver", "")), mean_iterations=float(void.diagnostics.get("mean_iterations", 0.0)),
        energy_error=float(void.energy_error), energy_error_base=float(base.energy_error), wall_s=time.time() - t0,
    )
    row.update(judge(row, **CRITERIA_DEFAULT))
    x_um, z_um, frames, ft = mv.plane_frames(void, cfg)
    np.savez_compressed(CASES_DIR / f"{cid}.npz", times=t, dT_base=dT_b, dT_void=void.dT_probe, dT_diff=sig["dT"], contrast=contrast,
                        dT_ideal=dT_i, pulse=void.pulse, analytic=np.asarray(ana["analytic"]) if ana.get("available", True) else np.zeros(0),
                        base_times=base.times, x_um=x_um, z_um=z_um, frames=frames, frame_times=ft)
    row["voids"] = case["voids"]
    jpath.write_text(json.dumps(row, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        mv.make_case_figure(case, row)
    except Exception as e:  # noqa: BLE001
        print(f"  [figure failed for {cid}: {e!r}]", flush=True)
    line = (f"{time.strftime('%H:%M:%S')}  {cid:16s} voids {row['n_components']:3d}  N={N:>9,}  peak {row['void_minus_base_K'] * 1e3:9.4g} mK at "
            f"{row['t_peak_s'] * 1e6:6.1f} us  ratio {row['ratio'] * 100:7.3f} %  via-ideal {row['via_minus_ideal_peak_K'] * 1e3:8.3g} mK  "
            f"{'가능' if row['detectable'] else '불가(' + row['limiting'] + ')'}  ({row['wall_s'] / 60:.1f} min)")
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    return row


def run_via_safe(path: Path):
    """A failing via must not stop the batch: the error is logged and the via is left for a later run."""
    try:
        return run_via(path)
    except Exception as e:  # noqa: BLE001
        line = f"{time.strftime('%H:%M:%S')}  {via_id(path):16s} FAILED: {e!r}"
        print(line, flush=True)
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--convert", action="store_true", help="only write the component / geometry summary of all vias")
    ap.add_argument("--only", type=str, default="", help="comma-separated sample/via, e.g. 144619/r1c4")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--refigure", action="store_true")
    args = ap.parse_args()
    for p in (OUT, CASES_DIR, FIG_DIR, SUM_DIR):
        p.mkdir(parents=True, exist_ok=True)
    if args.convert:
        convert_all()
        return
    files = via_files()
    if args.only:
        keys = {k.strip().replace("/", "_") for k in args.only.split(",")}
        files = [p for p in files if via_id(p) in keys]
    if args.refigure:
        for p in files:
            jp = CASES_DIR / f"{via_id(p)}.json"
            if jp.exists():
                mv.make_case_figure(case_dict(load_via(p), via_id(p)), json.loads(jp.read_text(encoding="utf-8")))
        return
    todo = [p for p in files if not (CASES_DIR / f"{via_id(p)}.json").exists()]
    print(f"{len(files)} vias, {len(todo)} to run, {args.workers} workers; conditions: {conditions()['source']}", flush=True)
    t0 = time.time()
    if args.workers <= 1:
        for p in todo:
            run_via_safe(p)
    else:
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            for _ in pool.imap_unordered(run_via_safe, todo):
                pass
    print(f"all done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
