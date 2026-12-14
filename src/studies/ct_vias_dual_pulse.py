"""CT vias, pump and probe on both faces (docs/ct-vias-dual-side-pulse-plan.md §2-§6): the 81 real TGV vias
under the four pulsed configurations x the nine pulse widths of the simulator's depth presets.

Configurations (plan §2; top = solver z = 0 of the top-pump run = last CT slice, as in the pulse GUI):
    a  top pump,    top probe     (reflection)     run "top",    pump-face probe
    b  top pump,    bottom probe  (transmission)   run "top",    far-face probe
    c  bottom pump, bottom probe  (reflection)     run "bottom", pump-face probe
    d  bottom pump, top probe     (transmission)   run "bottom", far-face probe
The "bottom" run loads the stack the other way round (VoxelMaterial.from_npz(pump_at_end=False)).

Method (plan §5): the model is linear, so the response to a square pulse of width tau is S(t) - S(t - tau) with S
the step response (transmission.pulse_from_step).  Per via four 3-D step runs (pump face top / bottom x target /
baseline = the voids filled with copper, same grid) give all nine pulse widths on both faces.  The time step starts
at DT0 (resolves the 17.2 ns pulse) and grows geometrically; the window T_END holds the far-face peak of the 2.76 ms
pulse.  Both faces get a thin uniform fine layer (DZ_FACE over FACE_LAYER, Numerics.dz_surface / surface_layer / far_layer) graded
to the 4 um voxel cap inside the rod.

Conditions (plan §4 + decisions of 2026-11-03): copper k 398 (simulator), glass soda-lime k 1.1 (client conditions),
void air k 0.026, Gaussian pump 1/e^2 radius 5 um, probes 4 um, R 0.60, C_TR -1.5e-4 /K (assumed), both faces
adiabatic (no bottom stack).  Energy per pulse width and pump face: the cases/<id>.json|npz files hold each via scaled to
a baseline reflection peak of 10 K; summarize() then gives all vias one common energy, the median of those 10 K energies
(common_energy.csv), so cases.csv, verdict.csv and sigma_ref.json are at the common energy.

Outputs (results/ct_vias_dual_pulse): cases/<id>.json|npz (+ cases/<id>/ step-run cache, cases/<id>_geom.npz),
cases.csv (via x config x pulse width, judgement of plan §6), verdict.csv (per via), void_stats.csv,
void_components.csv, run.log.  Validation (plan §5): validation.md, validation/*.json.
Run from src:
    .venv\\Scripts\\python.exe studies\\ct_vias_dual_pulse.py --validate 2d
    .venv\\Scripts\\python.exe studies\\ct_vias_dual_pulse.py --only 173419/r2c3,173419/r6c3,144619/r1c4 --workers 3
    .venv\\Scripts\\python.exe studies\\ct_vias_dual_pulse.py --all --workers 3      # every via (cached per run)
    .venv\\Scripts\\python.exe studies\\ct_vias_dual_pulse.py --summary              # cases.csv / verdict.csv / void stats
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
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(SRC))

from ttr_sim import VoidSpec  # noqa: E402
from ttr_sim.analysis import shape_diff  # noqa: E402
from ttr_sim.materials import AIR, COPPER, Material  # noqa: E402
from ttr_sim.presets import DEPTH_PRESETS  # noqa: E402
from ttr_sim.solver import baseline_config  # noqa: E402
from ttr_sim.solver3d import count_unknowns, fit_resolution  # noqa: E402
from ttr_sim.transmission import cw_config, pulse_config, pulse_from_step, run_pulse_response, run_step_response  # noqa: E402
from ttr_sim.voxels import VoxelMaterial  # noqa: E402

CT_DIR = SRC.parent / "CT 데이터 - voxels_ml_cu_r1"
OUT = SRC / "results" / "ct_vias_dual_pulse"
CASES_DIR, VAL_DIR, LOG = OUT / "cases", OUT / "validation", OUT / "run.log"
UM = 1e-6

# ----------------------------------------------------------------------------- conditions (plan §4)
GLASS = Material("Glass k 1.1 (soda-lime rho cp, client conditions)", k=1.1, rho=2500.0, cp=840.0)
PUMP_W, PROBE_W = 5 * UM, 4 * UM
REFL, C_TR = 0.60, -1.5e-4
K_VOID = 0.026
P_STEP = 1.0                      # incident step power, W (any value: the energy is scaled afterwards)
DT_ALLOWED = 10.0                 # baseline reflection peak after the energy scaling, K
TAUS = [p.tau_p for p in DEPTH_PRESETS]
TAU_RANGES = [p.depth_range.replace(" μm", "").replace("~", "–") for p in DEPTH_PRESETS]

# ----------------------------------------------------------------------------- numerics (validation.md)
T_END = 10e-3                     # window: far-face peak of the 2.76 ms pulse inside (validation 2d)
DT0 = 1e-9                        # first time step (17.2 ns pulse / 17)
GROWTH = 1.10                     # per-step growth of dt (applied in blocks of 8; 2-D check: peaks within 0.31 %)
DZ_FACE = 0.25 * UM               # uniform fine spacing at both faces
FACE_LAYER = 2.0 * UM             # thickness of the fine layer at each face (graded to the 4 um cap beyond it)
DZ_INNER = 4.0 * UM               # dz of the rod interior / void zones (the voxel cap, as in studies/ct_vias_4config.py)
DR = 1.0 * UM                     # radial spacing of the spot zone (= w / 5, as in the earlier 3-D runs)

CONFIGS = {"a": ("top", "pump"), "b": ("top", "far"), "c": ("bottom", "pump"), "d": ("bottom", "far")}
CONFIG_LABEL = {"a": "a) 상단 펌프 · 상단 프로브 (반사)", "b": "b) 상단 펌프 · 하단 프로브 (투과)",
                "c": "c) 하단 펌프 · 하단 프로브 (반사)", "d": "d) 하단 펌프 · 상단 프로브 (투과)"}
REFLECTION_OF = {"top": "a", "bottom": "c"}
PILOT = ["173419_r2c3", "173419_r6c3", "144619_r1c4"]

# ----------------------------------------------------------------------------- judgement (plan §6)
N_SIGMA = 3.0
CRITERIA = {                      # name -> (sigma, relative floor c_min, energy basis K)
    "default": (1e-6, 0.03, 10.0),
    "sigma1e-5": (1e-5, 0.03, 10.0),
    "sigma1e-7": (1e-7, 0.03, 10.0),
    "rel2pct": (1e-6, 0.02, 10.0),
    "rel5pct": (1e-6, 0.05, 10.0),
    "E1K": (1e-6, 0.03, 1.0),
    "E50K": (1e-6, 0.03, 50.0),
}


def numerics_kw(dz_face: float = DZ_FACE, layer: float = FACE_LAYER, dt0: float = DT0, growth: float = GROWTH,
                t_end: float = T_END) -> dict:
    return dict(dz_face=dz_face, layer=layer, dt0=dt0, growth=growth, t_end=t_end)


def _builder_kw(R_cu: float, L: float, nk: dict, pump_w: float = PUMP_W, probe_w: float = PROBE_W) -> dict:
    return dict(reflectivity=REFL, L=L, R_cu=R_cu, pump_radius=pump_w, probe_w=probe_w, t_end=nk["t_end"], dz=DZ_INNER, dz_surface=nk["dz_face"],
                dr=DR, far_layer=nk["layer"], surface_layer=nk["layer"], copper=COPPER, silica=GLASS, beam="gaussian", c_tr=C_TR)


def step_config(R_cu: float, L: float, void: VoidSpec | None = None, nk: dict | None = None, **kw):
    """Step (CW) configuration: dt starts at nk['dt0'] and grows by nk['growth'] per step from t = 0."""
    nk = nk or numerics_kw()
    fo = nk["dt0"] * COPPER.alpha / DZ_INNER ** 2
    return cw_config(power=P_STEP, void=void, dt_growth=nk["growth"], fo=fo, **_builder_kw(R_cu, L, nk, **kw))


def direct_pulse_config(tau: float, R_cu: float, L: float, void: VoidSpec | None = None, nk: dict | None = None,
                        n_pulse: int = 50, growth: float = 1.03, **kw):
    """Direct square pulse on the same grid (same surface layers): constant dt = tau / n_pulse while it is on."""
    nk = nk or numerics_kw()
    fo = (tau / n_pulse) * COPPER.alpha / DZ_INNER ** 2
    return pulse_config(tau_p=tau, energy=P_STEP * tau, void=void, dt_growth=growth, fo=fo, **_builder_kw(R_cu, L, nk, **kw))


def via_files() -> list[Path]:
    return sorted(CT_DIR.glob("*/*.npz"))


def via_id(path: Path) -> str:
    return f"{path.parent.name}_{path.stem}"


def via_path(cid: str) -> Path:
    s, v = cid.split("_", 1)
    return CT_DIR / s / f"{v}.npz"


def load_side(path: Path, side: str) -> VoxelMaterial:
    """side 'top': solver z = 0 = last CT slice (pump_at_end=True); 'bottom': z = 0 = first CT slice."""
    return VoxelMaterial.from_npz(path, pump_at_end=(side == "top"))


def via_config(vx: VoxelMaterial, nk: dict | None = None, **kw):
    R_cu = float(vx.footprint_radius().max()) + 1.5e-6
    cfg = step_config(R_cu, float(vx.length), nk=nk, **kw)
    template = VoidSpec(enabled=True, k=K_VOID, rho_cp=AIR.rho_cp, shape="ellipse")
    prim, extra = vx.zoning_voids(template, cfg.numerics.void_cells)
    return fit_resolution(replace(cfg, void=prim, extra_voids=extra, voxel=vx))


def log(msg: str):
    print(msg, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


# ----------------------------------------------------------------------------- step runs (cached one by one)
def run_step_cached(cfg, path: Path, tag: str = "") -> dict:
    """One step run -> dict(t, S_pump, S_far, meta).  Cached in `path` (npz) so a stopped via resumes per run."""
    if path.exists():
        d = np.load(path, allow_pickle=False)
        return dict(t=d["t"], S_pump=d["S_pump"], S_far=d["S_far"], meta=json.loads(str(d["meta"])))
    t0 = time.time()
    nc, nth, N = count_unknowns(cfg) if cfg.voxel is not None else (0, 1, 0)
    r = run_step_response(cfg, store_fields=False)
    diag = r.result.diagnostics
    meta = dict(n_unknowns=int(N or r.result.n_cells), n_rz_cells=int(nc), n_theta=int(nth), n_steps=int(r.result.n_steps),
                void_cells=int(cfg.numerics.void_cells), R_cu_um=cfg.geometry.R_cu / UM, P_abs_W=float(r.P_abs),
                energy_error=float(r.energy_error), solver=str(diag.get("solver", "")),
                mean_iterations=float(diag.get("mean_iterations", 0.0)), wall_s=time.time() - t0,
                nz=int(diag.get("nz", r.result.grid.nz)), nr=int(diag.get("nr", r.result.grid.nr)),
                dz_first_um=float(r.result.grid.dz_c[0] / UM), warnings=list(r.warnings))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, t=r.t, S_pump=r.dT_pump, S_far=r.dT_far, meta=json.dumps(meta))
    if tag:
        log(f"  {tag}: N {meta['n_unknowns']:,} ({nc}x{nth}), {meta['n_steps']} steps, {meta['wall_s'] / 60:.1f} min, "
            f"energy error {meta['energy_error']:.1e}")
    return dict(t=r.t, S_pump=r.dT_pump, S_far=r.dT_far, meta=meta)


def peak(t, y) -> tuple:
    i = int(np.argmax(np.abs(y)))
    return float(y[i]), float(t[i])


def pulse_metrics(steps: dict) -> tuple[dict, dict]:
    """steps[(side, kind)] -> step-run dicts.  Returns (per-tau / per-config metrics, curves for the npz)."""
    out, curves = {"taus": []}, {}
    for side in ("top", "bottom"):
        for kind in ("target", "base"):
            s = steps[(side, kind)]
            curves[f"step_{side}_{kind}_t"] = s["t"]
            curves[f"step_{side}_{kind}_pump"] = s["S_pump"]
            curves[f"step_{side}_{kind}_far"] = s["S_far"]
    for k, tau in enumerate(TAUS):
        row = dict(k=k, tau_s=tau, range_um=TAU_RANGES[k], sides={}, configs={})
        y = {}
        for side in ("top", "bottom"):
            tt, tb = steps[(side, "target")]["t"], steps[(side, "base")]["t"]
            assert np.array_equal(tt, tb), "target and baseline must share the time grid"
            for kind in ("target", "base"):
                for face in ("pump", "far"):
                    t_out, y[(side, kind, face)] = pulse_from_step(tt, steps[(side, kind)][f"S_{face}"], tau)
            y[(side, "t")] = t_out
            yb_ref = y[(side, "base", "pump")]
            scale = DT_ALLOWED / float(np.max(yb_ref))           # K per K: baseline reflection peak -> 10 K
            P_abs = steps[(side, "base")]["meta"]["P_abs_W"]
            row["sides"][side] = dict(scale=scale, E_inc_J=scale * P_STEP * tau, E_abs_J=scale * P_abs * tau)
            curves[f"k{k}_{side}_t"] = t_out
        for cfg_name, (side, face) in CONFIGS.items():
            t = y[(side, "t")]
            s = row["sides"][side]["scale"]
            dt_t, dt_b = s * y[(side, "target", face)], s * y[(side, "base", face)]
            rr_t, rr_b = C_TR * dt_t, C_TR * dt_b
            curves[f"k{k}_{cfg_name}_target"] = rr_t
            curves[f"k{k}_{cfg_name}_base"] = rr_b
            Pt, tpt = peak(t, rr_t)
            Pb, tpb = peak(t, rr_b)
            d = rr_t - rr_b
            i_d = int(np.argmax(np.abs(d)))
            try:
                sd = shape_diff(t, dt_t, dt_b, t_min=float(t[1]), scaling="peak")
                sdv, sdt = sd["value"], sd["t_at"]
            except ValueError:
                sdv, sdt = float("nan"), float("nan")
            row["configs"][cfg_name] = dict(
                P_target=abs(Pt), P_base=abs(Pb), P_target_signed=Pt, P_base_signed=Pb, t_peak_target_s=tpt, t_peak_base_s=tpb,
                r=(abs(Pt) - abs(Pb)) / abs(Pb), delta=abs(Pt) - abs(Pb),
                max_abs_diff=float(d[i_d]), t_max_abs_diff_s=float(t[i_d]),
                dT_peak_target_K=float(np.max(dt_t)), dT_peak_base_K=float(np.max(dt_b)),
                shape_diff=sdv, shape_diff_t_s=sdt, peak_at_window_end=bool(tpb >= 0.98 * t[-1] or tpt >= 0.98 * t[-1]))
        for side, refl, trans in (("top", "a", "b"), ("bottom", "c", "d")):
            ct, cb = row["configs"][refl], row["configs"][trans]
            rt_t, rt_b = ct["P_target"] / cb["P_target"], ct["P_base"] / cb["P_base"]
            row["sides"][side].update(refl_trans_target=rt_t, refl_trans_base=rt_b, refl_trans_change=rt_t / rt_b - 1.0)
        out["taus"].append(row)
    return out, curves


# ----------------------------------------------------------------------------- geometry statistics (for keywords / figures)
def void_geometry(path: Path) -> tuple[dict, list, dict]:
    """Statistics in the top-pump orientation (z = 0 = top = last CT slice): via row, component rows, arrays."""
    vx = load_side(path, "top")
    s = vx.summary()
    comps = s["components"]
    Rw = vx.wall_radius() / UM
    nz = len(Rw)
    zc = (np.arange(nz) + 0.5) * vx.spacing[0] / UM
    lab = vx.labels
    dz, dy, dx = vx.spacing
    vol_cu = s["copper_volume_um3"]
    row = dict(id=via_id(path), length_um=s["length_um"], n_components=s["n_components"], void_volume_um3=s["void_volume_um3"],
               void_fraction_pct=100.0 * s["void_volume_um3"] / max(1e-30, vol_cu + s["void_volume_um3"]),
               largest_eq_diam_um=comps[0]["eq_diameter_um"] if comps else 0.0,
               largest_z_center_um=comps[0]["z_center_um"] if comps else float("nan"),
               largest_r_center_um=comps[0]["r_center_um"] if comps else float("nan"),
               n_ge_5um=sum(c["eq_diameter_um"] >= 5 for c in comps), n_ge_10um=sum(c["eq_diameter_um"] >= 10 for c in comps),
               n_ge_20um=sum(c["eq_diameter_um"] >= 20 for c in comps),
               any_touches_top=any(c["touches_pump_face"] for c in comps), any_touches_bottom=any(c["touches_far_face"] for c in comps),
               any_touches_wall=any(c["touches_wall"] for c in comps),
               top_copper_fraction=vx.pump_face_copper_fraction(30e-6),
               wall_R_min_um=float(Rw.min()), wall_R_max_um=float(Rw.max()), wall_R_mean_um=float(Rw.mean()),
               wall_R_top_um=float(Rw[0]), wall_R_bottom_um=float(Rw[-1]))
    # void volume in the upper / middle / lower third (of the void voxels)
    void = lab == 2
    per_slice = void.sum(axis=(1, 2)) * dz * dy * dx * 1e18
    third = np.array_split(per_slice, 3)
    tot = max(1e-30, per_slice.sum())
    row.update(void_frac_upper=float(third[0].sum() / tot), void_frac_middle=float(third[1].sum() / tot),
               void_frac_lower=float(third[2].sum() / tot))
    for q in range(11):                                     # wall radius profile at 0, 10, ..., 100 % depth
        row[f"wall_R_{q * 10:03d}pct_um"] = float(np.interp(q / 10 * zc[-1], zc, Rw))
    crows = []
    for c in comps:
        crows.append(dict(id=row["id"], index=c["index"], volume_um3=c["volume_um3"], eq_diameter_um=c["eq_diameter_um"],
                          z_top_um=c["depth_um"], z_bottom_um=c["z_bottom_um"], z_center_um=c["z_center_um"],
                          z_extent_um=c["z_bottom_um"] - c["depth_um"], r_center_um=c["r_center_um"], theta_deg=c["theta_deg"],
                          r_half_um=c["r_half_um"], thickness_um=c["thickness_um"],
                          aspect_c_over_a=c["thickness_um"] / max(1e-9, 2.0 * c["r_half_um"]),
                          touches_top=c["touches_pump_face"], touches_bottom=c["touches_far_face"], touches_wall=c["touches_wall"],
                          n_voxels=c["n_voxels"]))
    arrays = dict(z_um=zc, wall_R_um=Rw, footprint_R_um=vx.footprint_radius() / UM,
                  void_proj_xz_um=void.sum(axis=1) * dy / UM, void_proj_yz_um=void.sum(axis=2) * dx / UM,
                  metal_xz=(lab >= 1).any(axis=1), metal_yz=(lab >= 1).any(axis=2),
                  x_um=(np.arange(lab.shape[2]) - vx.centre[1]) * dx / UM, y_um=(np.arange(lab.shape[1]) - vx.centre[0]) * dy / UM,
                  void_per_slice_um3=per_slice)
    return row, crows, arrays


# ----------------------------------------------------------------------------- one via
def run_via(path: Path, nk: dict | None = None) -> dict:
    cid = via_id(path)
    jpath = CASES_DIR / f"{cid}.json"
    if jpath.exists():
        return json.loads(jpath.read_text(encoding="utf-8"))
    t_start = time.time()
    steps, runs = {}, {}
    for side in ("top", "bottom"):
        vx = load_side(path, side)
        cfg = via_config(vx, nk=nk)
        for kind, c in (("target", cfg), ("base", baseline_config(cfg))):
            steps[(side, kind)] = run_step_cached(c, CASES_DIR / cid / f"{side}_{kind}.npz", tag=f"{cid} {side} {kind}")
            runs[f"{side}_{kind}"] = steps[(side, kind)]["meta"]
    metrics, curves = pulse_metrics(steps)
    grow, crows, arrays = void_geometry(path)
    res = dict(id=cid, geometry=grow, components=crows[:20], runs=runs, conditions=conditions_dict(nk), **metrics,
               wall_s=sum(m["wall_s"] for m in runs.values()), wall_s_this_session=time.time() - t_start)
    np.savez_compressed(CASES_DIR / f"{cid}.npz", **curves)
    np.savez_compressed(CASES_DIR / f"{cid}_geom.npz", **arrays)
    jpath.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    best = max(((abs(row["configs"][c]["r"]), c, row["k"]) for row in metrics["taus"] for c in CONFIGS), default=(0, "", 0))
    log(f"{cid} done: {sum(m['n_steps'] for m in runs.values())} steps total, {res['wall_s'] / 60:.1f} min | max |r| {best[0] * 100:.2f} % "
        f"({best[1]}, tau {TAUS[best[2]] * 1e6:.4g} us)")
    return res


def run_via_safe(path: Path):
    try:
        return run_via(path)
    except Exception as e:  # noqa: BLE001
        import traceback
        log(f"{via_id(path)} FAILED: {e!r}\n{traceback.format_exc()}")
        return None


def conditions_dict(nk: dict | None = None) -> dict:
    nk = nk or numerics_kw()
    return dict(copper=dict(k=COPPER.k, rho=COPPER.rho, cp=COPPER.cp), glass=dict(name=GLASS.name, k=GLASS.k, rho=GLASS.rho, cp=GLASS.cp),
                k_void=K_VOID, pump_w_um=PUMP_W / UM, probe_w_um=PROBE_W / UM, beam="gaussian", reflectivity=REFL, c_tr=C_TR,
                faces="adiabatic (no bottom stack)", dT_allowed_K=DT_ALLOWED, taus_s=TAUS, t_end_s=nk["t_end"], dt0_s=nk["dt0"],
                dt_growth=nk["growth"], dz_face_um=nk["dz_face"] / UM, face_layer_um=nk["layer"] / UM, dr_um=DR / UM, dz_cap_um=4.0)


# ----------------------------------------------------------------------------- common pulse energy (plan, 2026-11-06 decision)
def common_scales(rows: list[dict]) -> dict[tuple[int, str], float]:
    """Energy shared by all vias, per pulse width and pump face: the median of the per-via 10 K energies."""
    return {(k, side): float(np.median([r["taus"][k]["sides"][side]["scale"] for r in rows]))
            for k in range(len(TAUS)) for side in ("top", "bottom")}


def apply_common_energy(rows: list[dict]) -> dict[tuple[int, str], float]:
    """Rescale the per-via 10 K results in place to the common energy (linear model); r and timing do not change."""
    common = common_scales(rows)
    for r in rows:
        for row in r["taus"]:
            fac = {side: common[(row["k"], side)] / sd["scale"] for side, sd in row["sides"].items()}
            for side, sd in row["sides"].items():
                for key in ("scale", "E_inc_J", "E_abs_J"):
                    sd[key] *= fac[side]
            for c, (side, _) in CONFIGS.items():
                m = row["configs"][c]
                for key in ("P_target", "P_base", "P_target_signed", "P_base_signed", "delta", "max_abs_diff", "dT_peak_target_K", "dT_peak_base_K"):
                    m[key] *= fac[side]
    return common


# ----------------------------------------------------------------------------- tables and judgement (plan §6)
def summarize():
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(CASES_DIR.glob("*.json"))]
    if not rows:
        print("no finished vias")
        return
    common = apply_common_energy(rows)
    with open(OUT / "common_energy.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["k", "tau_s", "side", "scale", "E_inc_J", "E_abs_J_median"])
        for (k, side), sc in common.items():
            w.writerow([k, TAUS[k], side, sc, sc * P_STEP * TAUS[k], float(np.median([r["taus"][k]["sides"][side]["E_abs_J"] for r in rows]))])
    # sigma_ref: relative spread of the baseline peaks between vias, per configuration and pulse width
    sig_ref = {}
    for c in CONFIGS:
        for k in range(len(TAUS)):
            pb = np.array([r["taus"][k]["configs"][c]["P_base"] for r in rows])
            sig_ref[(c, k)] = float(np.std(pb, ddof=1) / np.mean(pb)) if len(pb) > 1 else float("nan")
    fields = ["id", "config", "config_label", "k", "tau_s", "range_um", "P_target", "P_base", "P_target_signed", "P_base_signed",
              "t_peak_target_s", "t_peak_base_s", "r", "delta", "max_abs_diff", "t_max_abs_diff_s", "shape_diff", "shape_diff_t_s",
              "dT_peak_target_K", "dT_peak_base_K", "energy_scale", "E_inc_J", "E_abs_J", "refl_trans_change", "peak_at_window_end",
              "sigma_ref", "n_vias_sigma_ref"]
    for name in CRITERIA:
        fields += [f"noise_ok_{name}", f"rel_ok_{name}", f"detect_{name}"]
    long_rows, verdict = [], []
    for r in rows:
        v = dict(id=r["id"])
        for name, (sigma, cmin, e_basis) in CRITERIA.items():
            hits = []
            for row in r["taus"]:
                for c, (side, _) in CONFIGS.items():
                    m = row["configs"][c]
                    noise_ok = abs(m["delta"]) * e_basis / DT_ALLOWED >= N_SIGMA * sigma
                    rel_ok = abs(m["r"]) >= cmin          # fixed threshold; sigma_ref is reported, not judged on
                    if noise_ok and rel_ok:
                        hits.append((abs(m["r"]), c, row["k"]))
                    m.setdefault("_j", {})[name] = (noise_ok, rel_ok, noise_ok and rel_ok)
            hits.sort(reverse=True)
            v[f"detect_{name}"] = bool(hits)
            v[f"n_hits_{name}"] = len(hits)
            v[f"hits_{name}"] = " ".join(f"{c}{k}" for _, c, k in hits)
        best = max((abs(row["configs"][c]["r"]), c, row["k"], row["configs"][c]["r"]) for row in r["taus"] for c in CONFIGS)
        v.update(max_abs_r=best[0], max_r=best[3], max_r_config=best[1], max_r_k=best[2], max_r_tau_s=TAUS[best[2]],
                 n_components=r["geometry"]["n_components"], void_fraction_pct=r["geometry"]["void_fraction_pct"],
                 largest_eq_diam_um=r["geometry"]["largest_eq_diam_um"])
        verdict.append(v)
        for row in r["taus"]:
            for c, (side, _) in CONFIGS.items():
                m = row["configs"][c]
                sd = row["sides"][side]
                lr = dict(id=r["id"], config=c, config_label=CONFIG_LABEL[c], k=row["k"], tau_s=row["tau_s"], range_um=row["range_um"],
                          energy_scale=sd["scale"], E_inc_J=sd["E_inc_J"], E_abs_J=sd["E_abs_J"], refl_trans_change=sd["refl_trans_change"],
                          sigma_ref=sig_ref[(c, row["k"])], n_vias_sigma_ref=len(rows),
                          **{f: m[f] for f in fields if f in m})
                for name in CRITERIA:
                    lr[f"noise_ok_{name}"], lr[f"rel_ok_{name}"], lr[f"detect_{name}"] = m["_j"][name]
                long_rows.append(lr)
    with open(OUT / "cases.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(long_rows)
    with open(OUT / "verdict.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(verdict[0]))
        w.writeheader()
        w.writerows(verdict)
    (OUT / "sigma_ref.json").write_text(json.dumps({f"{c}_k{k}": v for (c, k), v in sig_ref.items()} | {"n_vias": len(rows)}, indent=1), encoding="utf-8")
    write_void_stats()
    print(f"{len(rows)} vias -> cases.csv ({len(long_rows)} rows), verdict.csv; detected (default): "
          f"{sum(v['detect_default'] for v in verdict)}")


def write_void_stats():
    vrows, crows = [], []
    for p in via_files():
        g, c, arrays = void_geometry(p)
        gp = CASES_DIR / f"{via_id(p)}_geom.npz"
        if not gp.exists():
            CASES_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(gp, **arrays)
        vrows.append(g)
        crows.extend(c)
    for name, rows in (("void_stats.csv", vrows), ("void_components.csv", crows)):
        with open(OUT / name, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


# ----------------------------------------------------------------------------- validation (plan §5)
def _cmp_peaks(t_d, y_d, t_step, S, tau) -> dict:
    """Direct pulse (t_d, y_d) vs S(t) - S(t - tau).  rel_same_t: at the direct run's peak instant (the main check:
    the direct peak sits on the node before the switch-off, tau - tau / n_pulse); rel_peak: each curve's own maximum
    (the step curve has the point tau (1 - 1e-9))."""
    t_s, y_s = pulse_from_step(t_step, S, tau)
    _, y_same = pulse_from_step(t_step, S, tau, t_out=t_d)
    pd_, tpd = peak(t_d, y_d)
    ps, tps = peak(t_s, y_s)
    i = int(np.argmax(np.abs(y_d)))
    return dict(peak_direct=pd_, peak_step=ps, rel_peak=(ps - pd_) / pd_, rel_same_t=float((y_same[i] - y_d[i]) / y_d[i]),
                t_peak_direct=tpd, t_peak_step=tps)


def validate_2d(variants=None) -> dict:
    """(a) 2-D cylinder (R 40 um, L 500 um) with an on-axis void (r_half 20 um, 10 um thick, top 25 um): the nine
    pulses run directly vs from the step, both faces, target and void-free; several step numerics."""
    R, L = 40 * UM, 500 * UM
    void = VoidSpec(enabled=True, depth=25 * UM, thickness=10 * UM, r_half=20 * UM, r_center=0.0, k=K_VOID, rho_cp=AIR.rho_cp, shape="ellipse")
    variants = variants or {"standard": numerics_kw(), "growth1.05": numerics_kw(growth=1.05), "growth1.03": numerics_kw(growth=1.03),
                            "dz_face_half": numerics_kw(dz_face=DZ_FACE / 2),
                            "dt0_0.5ns": numerics_kw(dt0=0.5e-9)}
    out = {"variants": {}, "void": dict(depth_um=25, thickness_um=10, r_half_um=20)}
    direct = {}
    for k, tau in enumerate(TAUS):
        for kind in ("target", "base"):
            cfg = direct_pulse_config(tau, R, L, void, n_pulse=100)
            if kind == "base":
                cfg = baseline_config(cfg)
            r = run_pulse_response(cfg, store_fields=False)
            direct[(k, kind)] = (r.t, r.dT_pump, r.dT_far, r.result.n_steps)
    for vname, nk in variants.items():
        cfg = step_config(R, L, void, nk=nk)
        t0 = time.time()
        st = run_step_response(cfg, store_fields=False)
        sb = run_step_response(baseline_config(cfg), store_fields=False)
        vres = dict(numerics={k: v for k, v in nk.items()}, n_steps=int(st.result.n_steps), n_cells=int(st.result.n_cells),
                    wall_s=time.time() - t0, taus=[])
        for k, tau in enumerate(TAUS):
            e = dict(k=k, tau_s=tau)
            for kind, s in (("target", st), ("base", sb)):
                td, yp, yf, nsd = direct[(k, kind)]
                e[f"{kind}_pump"] = _cmp_peaks(td, yp, s.t, s.dT_pump, tau)
                e[f"{kind}_far"] = _cmp_peaks(td, yf, s.t, s.dT_far, tau)
                e[f"{kind}_direct_steps"] = int(nsd)
            for face in ("pump", "far"):
                rd = e[f"target_{face}"]["peak_direct"] / e[f"base_{face}"]["peak_direct"] - 1.0
                rs = e[f"target_{face}"]["peak_step"] / e[f"base_{face}"]["peak_step"] - 1.0
                e[f"r_{face}"] = dict(direct=rd, step=rs, diff=rs - rd)
            vres["taus"].append(e)
        worst = max(abs(e[f"{kd}_{f}"]["rel_peak"]) for e in vres["taus"] for kd in ("target", "base") for f in ("pump", "far"))
        vres["worst_rel_peak"] = worst
        vres["worst_rel_same_t"] = max(abs(e[f"{kd}_{f}"]["rel_same_t"]) for e in vres["taus"] for kd in ("target", "base") for f in ("pump", "far"))
        out["variants"][vname] = vres
        print(f"[2d] {vname}: {vres['n_steps']} steps, {vres['n_cells']} cells, worst peak deviation {worst * 100:.3f} % (same instant {vres['worst_rel_same_t'] * 100:.3f} %)", flush=True)
        for e in vres["taus"]:
            print(f"   tau {e['tau_s'] * 1e6:9.4g} us  pump {e['target_pump']['rel_peak'] * 100:+.3f} ({e['target_pump']['rel_same_t'] * 100:+.3f}) % far {e['target_far']['rel_peak'] * 100:+.3f} ({e['target_far']['rel_same_t'] * 100:+.3f}) %"
                  f"  r_pump d/s {e['r_pump']['direct'] * 100:+.3f}/{e['r_pump']['step'] * 100:+.3f} %  r_far {e['r_far']['direct'] * 100:+.3f}/{e['r_far']['step'] * 100:+.3f} %"
                  f"  t_far_peak {e['base_far']['t_peak_step'] * 1e3:.3f} ms", flush=True)
    out["window"] = dict(t_end_s=T_END, far_peak_t_ms_longest=out["variants"]["standard"]["taus"][-1]["base_far"]["t_peak_step"] * 1e3)
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    (VAL_DIR / "a_2d.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def validate_3d_direct(cid: str = "173419_r6c3", ks=(0, 5, 8)) -> dict:
    """(b) one via in 3-D (top pump, target): pulses `ks` run directly on the same grid vs from the cached step."""
    path = via_path(cid)
    vx = load_side(path, "top")
    cfg = via_config(vx)
    s = run_step_cached(cfg, CASES_DIR / cid / "top_target.npz", tag=f"{cid} top target")
    out = dict(id=cid, taus=[])
    for k in ks:
        tau = TAUS[k]
        dcfg = direct_pulse_config(tau, cfg.geometry.R_cu, cfg.geometry.L, n_pulse=40, growth=1.05)
        dcfg = fit_resolution(replace(dcfg, void=cfg.void, extra_voids=cfg.extra_voids, voxel=vx,
                                      numerics=replace(dcfg.numerics, void_cells=cfg.numerics.void_cells)))
        assert count_unknowns(dcfg) == count_unknowns(cfg), "direct pulse must use the step grid"
        t0 = time.time()
        r = run_pulse_response(dcfg, store_fields=False)
        e = dict(k=k, tau_s=tau, direct_steps=int(r.result.n_steps), wall_s=time.time() - t0,
                 pump=_cmp_peaks(r.t, r.dT_pump, s["t"], s["S_pump"], tau), far=_cmp_peaks(r.t, r.dT_far, s["t"], s["S_far"], tau))
        out["taus"].append(e)
        log(f"[3d-b] {cid} tau {tau * 1e6:.4g} us: pump {e['pump']['rel_peak'] * 100:+.3f} % (same t {e['pump']['rel_same_t'] * 100:+.3f} %), far {e['far']['rel_peak'] * 100:+.3f} % (same t {e['far']['rel_same_t'] * 100:+.3f} %) "
            f"({e['wall_s'] / 60:.1f} min)")
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    (VAL_DIR / f"b_3d_direct_{cid}_k{'-'.join(map(str, ks))}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def validate_flip(cid: str = "173419_r2c3") -> dict:
    """(c) reciprocity / flip in 3-D: pump radius = probe radius (4 um), top pump vs bottom pump.  The operator is
    symmetric, so the far-face rise of one run equals that of the other per absorbed power (b == d) up to the
    grid difference between the two orientations."""
    path = via_path(cid)
    res = {}
    for side in ("top", "bottom"):
        vx = load_side(path, side)
        cfg = via_config(vx, pump_w=PROBE_W)
        res[side] = run_step_cached(cfg, VAL_DIR / f"c_flip_{cid}_{side}.npz", tag=f"[3d-c] {cid} {side} (pump 4 um)")
    t = res["top"]["t"]
    b = res["top"]["S_far"] / res["top"]["meta"]["P_abs_W"]
    d = np.interp(t, res["bottom"]["t"], res["bottom"]["S_far"]) / res["bottom"]["meta"]["P_abs_W"]
    out = dict(id=cid, step_far_max_rel_dev=float(np.max(np.abs(b - d)) / np.max(np.abs(b))), taus=[],
               P_abs_top=res["top"]["meta"]["P_abs_W"], P_abs_bottom=res["bottom"]["meta"]["P_abs_W"])
    for k, tau in enumerate(TAUS):
        _, yb = pulse_from_step(t, b, tau)
        _, yd = pulse_from_step(t, d, tau)
        out["taus"].append(dict(k=k, tau_s=tau, peak_b=float(yb.max()), peak_d=float(yd.max()), rel=float(yd.max() / yb.max() - 1.0)))
    (VAL_DIR / f"c_flip_{cid}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    log(f"[3d-c] {cid}: step far max dev {out['step_far_max_rel_dev'] * 100:.3f} %, pulse peaks d/b - 1: "
        + ", ".join(f"{e['rel'] * 100:+.3f}" for e in out["taus"]))
    return out


def validate_dz(cid: str = "173419_r2c3") -> dict:
    """(d) surface grid convergence: top target with DZ_FACE / 2 vs the standard run (from the via cache)."""
    path = via_path(cid)
    vx = load_side(path, "top")
    std = run_step_cached(via_config(vx), CASES_DIR / cid / "top_target.npz", tag=f"{cid} top target")
    fine = run_step_cached(via_config(vx, nk=numerics_kw(dz_face=DZ_FACE / 2)), VAL_DIR / f"d_dz_half_{cid}.npz", tag=f"[3d-d] {cid} dz/2")
    out = dict(id=cid, taus=[], n_unknowns_std=std["meta"]["n_unknowns"], n_unknowns_fine=fine["meta"]["n_unknowns"])
    for k, tau in enumerate(TAUS):
        e = dict(k=k, tau_s=tau)
        for face in ("pump", "far"):
            _, ys = pulse_from_step(std["t"], std[f"S_{face}"], tau)
            _, yf = pulse_from_step(fine["t"], fine[f"S_{face}"], tau)
            e[face] = dict(std=float(ys.max()), fine=float(yf.max()), rel=float(ys.max() / yf.max() - 1.0))
        out["taus"].append(e)
    (VAL_DIR / f"d_dz_{cid}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    log(f"[3d-d] {cid}: peak std/fine - 1 pump: " + ", ".join(f"{e['pump']['rel'] * 100:+.3f}" for e in out["taus"])
        + " | far: " + ", ".join(f"{e['far']['rel'] * 100:+.3f}" for e in out["taus"]))
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", choices=["2d", "b", "c", "d"], default=None)
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--ks", type=str, default="0,5,8", help="--validate b: pulse indices")
    args = ap.parse_args()
    for p in (OUT, CASES_DIR, VAL_DIR):
        p.mkdir(parents=True, exist_ok=True)
    if args.validate == "2d":
        validate_2d()
        return
    if args.validate == "b":
        validate_3d_direct(ks=tuple(int(x) for x in args.ks.split(",")))
        return
    if args.validate == "c":
        validate_flip()
        return
    if args.validate == "d":
        validate_dz()
        return
    if args.summary:
        summarize()
        return
    files = via_files()
    if args.only:
        keys = {k.strip().replace("/", "_") for k in args.only.split(",")}
        files = [p for p in files if via_id(p) in keys]
    elif not args.all:
        files = [p for p in files if via_id(p) in PILOT]
    todo = [p for p in files if not (CASES_DIR / f"{via_id(p)}.json").exists()]
    nfile = OUT / "unknowns_all.json"                  # largest vias first: shorter tail with a fixed worker count
    if nfile.exists():
        nall = json.loads(nfile.read_text(encoding="utf-8"))
        todo.sort(key=lambda p: -sum(v.get("N", 0) for v in nall.get(via_id(p), {}).values()))
    log(f"{len(files)} vias, {len(todo)} to run, {args.workers} workers")
    t0 = time.time()
    if args.workers <= 1:
        for p in todo:
            run_via_safe(p)
    else:
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            for _ in pool.imap_unordered(run_via_safe, todo):
                pass
    log(f"runs done in {(time.time() - t0) / 60:.1f} min")
    summarize()


if __name__ == "__main__":
    main()
