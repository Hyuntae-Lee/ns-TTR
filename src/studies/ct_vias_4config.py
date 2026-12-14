"""Real CT vias under the four transmission measurement configurations (CW / 100 us pulse x pump face / far face)
with the conditions of the client cross-check (studies/client_crosscheck.py: copper k 400, soda-lime glass k 1.1,
Gaussian pump 5 um, probes 4 um, absorbed 10 mW CW / 10 uJ pulse, window 20 ms) and its two time-domain metrics
(analysis.height_ratio / shape_diff, judgement line 2 %).

Each via ('CT 데이터 - voxels_ml_cu_r1/<sample>/<via>.npz', labels 0 glass / 1 Cu / 2 void, pump face = last CT
slice) is run in 3-D voxel by voxel (ttr_sim.voxels), twice per mode: as it is and with its voids filled with copper
(solver.baseline_config -> VoxelMaterial.filled_copy, the same grid).  A cheap 2-D run of the ideal 40 um cylinder
under the same conditions gives the reference a measurement would be compared with (the real tapered wall shifts the
curves even without voids).  Numerics for 3-D: dz 4 um (the voxel cap), pulse-phase Fourier number 10 (2-D check:
far-face metrics unchanged, pump-face "right after the pulse" metric 5-8 % low; `--calibrate` writes the numbers).

Outputs (results/ct_vias_4config): cases/<id>.json|npz, cases.csv, calibration.json, figs/<id>.png, summary.md, run.log.
Run from src:
    .venv\\Scripts\\python.exe studies\\ct_vias_4config.py --calibrate
    .venv\\Scripts\\python.exe studies\\ct_vias_4config.py --only 173419/r2c3 --workers 1
    .venv\\Scripts\\python.exe studies\\ct_vias_4config.py --workers 3            # the selected vias (SELECTED), cached
    .venv\\Scripts\\python.exe studies\\ct_vias_4config.py --all --workers 3      # every via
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
sys.path.insert(0, str(SRC / "studies"))

import client_crosscheck as A  # noqa: E402
from ttr_sim import VoidSpec  # noqa: E402
from ttr_sim.materials import AIR  # noqa: E402
from ttr_sim.solver import baseline_config  # noqa: E402
from ttr_sim.solver3d import count_unknowns, fit_resolution  # noqa: E402
from ttr_sim.transmission import cw_config, pulse_config  # noqa: E402
from ttr_sim.voxels import VoxelMaterial  # noqa: E402

CT_DIR = SRC.parent / "CT 데이터 - voxels_ml_cu_r1"
OUT = SRC / "results" / "ct_vias_4config"
CASES_DIR, FIG_DIR, LOG = OUT / "cases", OUT / "figs", OUT / "run.log"
UM = 1e-6
DZ_3D = 4e-6                      # voxel cap of VoxelMaterial.dz_cap
FO_PULSE = 10.0                   # pulse-phase Fourier number for 3-D (0.5 in 2-D)
K_VOID = 0.026
R_IDEAL = 40e-6
# representative vias (results/ct_vias: the 3 detectable surface-touching ones, the largest buried voids, mid-depth,
# far-face side, and a void-free via for the wall effect)
SELECTED = ["173419_r2c3", "173419_r6c3", "144619_r5c5", "173419_r3c4", "144619_r1c4", "144619_r6c3", "173419_r6c1",
            "144619_r1c5", "173419_r5c2", "144619_r3c5"]
GROUP = {"173419_r2c3": "void 없음 (벽 효과)", "173419_r6c3": "펌프면 접촉 void", "144619_r5c5": "펌프면 접촉 void", "173419_r3c4": "펌프면 접촉 void",
         "144619_r1c4": "큰 매몰 void (≈100 µm)", "144619_r6c3": "큰 매몰 void (≈70 µm)", "173419_r6c1": "중간 깊이 void (≈180 µm)",
         "144619_r1c5": "중간 깊이 void (≈160 µm)", "173419_r5c2": "반대면 쪽 void (≈490 µm)", "144619_r3c5": "반대면 쪽 void (≈455 µm)"}


def via_files() -> list[Path]:
    return sorted(CT_DIR.glob("*/*.npz"))


def via_id(path: Path) -> str:
    return f"{path.parent.name}_{path.stem}"


def load_via(path: Path) -> VoxelMaterial:
    return VoxelMaterial.from_npz(path, pump_at_end=True)


# ----------------------------------------------------------------------------- configuration
def base_kwargs(R_cu: float, L: float, dz: float) -> dict:
    return dict(reflectivity=0.0, L=L, R_cu=R_cu, pump_radius=A.PUMP_RADIUS, probe_w=A.PROBE_RADIUS, t_end=A.T_END, dz=dz,
                copper=A.CU_CLIENT, silica=A.GLASS_CLIENT, beam="gaussian")


def build(mode: str, R_cu: float, L: float, dz: float, fo: float | None = None):
    kw = base_kwargs(R_cu, L, dz)
    if mode == "cw":
        return cw_config(power=A.P_CW, **kw)
    return pulse_config(tau_p=A.TAU_P, energy=A.E_PULSE, **({} if fo is None else dict(fo=fo)), **kw)


def via_config(mode: str, vx: VoxelMaterial):
    R_cu = float(vx.footprint_radius().max()) + 1.5e-6
    cfg = build(mode, R_cu, float(vx.length), DZ_3D, FO_PULSE if mode == "pulse" else None)
    template = VoidSpec(enabled=True, k=K_VOID, rho_cp=AIR.rho_cp, shape="ellipse")
    prim, extra = vx.zoning_voids(template, cfg.numerics.void_cells)
    return fit_resolution(replace(cfg, void=prim, extra_voids=extra, voxel=vx))


def ideal_config(mode: str, L: float):
    """Ideal 40 um cylinder without voids, same conditions, 2-D (same dz and pulse-phase step as the 3-D runs)."""
    return build(mode, R_IDEAL, L, DZ_3D, FO_PULSE if mode == "pulse" else None)


# ----------------------------------------------------------------------------- calibration of the 3-D numerics (2-D)
def calibrate() -> dict:
    """The client disc (⌀60 x 10 um, centre depth 20 / 250 um) in 2-D with the phase-A numerics (dz 2.5 um, Fo 0.5)
    and with the 3-D numerics (dz 4 um, Fo 10): ratio of the metrics = the bias of the 3-D runs."""
    out = {}
    for mode in A.MODES:
        for z in (20.0, 250.0):
            ref = A.make_config(mode, z)
            coarse = replace(build(mode, A.R_CU, A.L, DZ_3D, FO_PULSE if mode == "pulse" else None), void=A.void_spec(z))
            rows = {}
            for tag, cfg in (("ref", ref), ("coarse", coarse)):
                rv, rb = A.run(cfg), A.run(baseline_config(cfg))
                rows[tag] = {f: A.face_metrics(mode, f, rv.t, getattr(rv, f"dT_{f}"), getattr(rb, f"dT_{f}")) for f in A.FACES}
                rows[tag]["n_steps"] = int(rv.result.n_steps)
            keys = ["height_floor10_pct", "shape_pct", "peak_base_K", "max_abs_diff_mK"] + (["height_after_pct", "height_during_pct"] if mode == "pulse" else [])
            out[f"{mode}_z{z:g}"] = {f: {k: dict(ref=rows["ref"][f][k], coarse=rows["coarse"][f][k],
                                                 ratio=(rows["coarse"][f][k] / rows["ref"][f][k] if rows["ref"][f][k] else float("nan")))
                                        for k in keys if k in rows["ref"][f]} for f in A.FACES}
            out[f"{mode}_z{z:g}"]["n_steps"] = dict(ref=rows["ref"]["n_steps"], coarse=rows["coarse"]["n_steps"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calibration.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in out.items():
        print(k, {f: {m: round(v[f][m]["ratio"], 3) for m in v[f]} for f in A.FACES}, v["n_steps"])
    return out


# ----------------------------------------------------------------------------- one via
def log(msg: str):
    print(msg, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def run_via(path: Path) -> dict:
    cid = via_id(path)
    jpath = CASES_DIR / f"{cid}.json"
    if jpath.exists():
        return json.loads(jpath.read_text(encoding="utf-8"))
    t_start = time.time()
    vx = load_via(path)
    s = vx.summary()
    comps = [c for c in s["components"]]
    res = dict(id=cid, group=GROUP.get(cid, "기타"), length_um=s["length_um"], wall_radius_um=s["wall_radius_um"],
               pump_face_copper_fraction=s["pump_face_copper_fraction"], n_components=s["n_components"],
               void_volume_um3=s["void_volume_um3"], copper_volume_um3=s["copper_volume_um3"],
               void_fraction_pct=100.0 * s["void_volume_um3"] / max(1e-30, s["copper_volume_um3"] + s["void_volume_um3"]),
               largest_eq_diam_um=(comps[0]["eq_diameter_um"] if comps else 0.0),
               largest_depth_um=(comps[0]["z_center_um"] if comps else float("nan")),
               largest_r_center_um=(comps[0]["r_center_um"] if comps else float("nan")),
               any_touches_pump_face=any(c["touches_pump_face"] for c in comps), any_touches_far_face=any(c["touches_far_face"] for c in comps),
               components=comps[:12], modes={})
    npz = {}
    for mode in A.MODES:
        t0 = time.time()
        cfg = via_config(mode, vx)
        nc, nth, N = count_unknowns(cfg)
        rv = A.run(cfg)
        rb = A.run(baseline_config(cfg))
        ri = A.run(ideal_config(mode, float(vx.length)))
        assert np.array_equal(rv.t, rb.t)
        t = rv.t
        m = dict(n_unknowns=int(N), n_rz_cells=int(nc), n_theta=int(nth), n_steps=int(rv.result.n_steps), void_cells=int(cfg.numerics.void_cells),
                 R_cu_um=cfg.geometry.R_cu / UM, solver=str(rv.result.diagnostics.get("solver", "")),
                 mean_iterations=float(rv.result.diagnostics.get("mean_iterations", 0.0)),
                 energy_error=float(rv.energy_error), energy_error_base=float(rb.energy_error), wall_s=time.time() - t0, faces={})
        for f in A.FACES:
            yv, yb, yi = getattr(rv, f"dT_{f}"), getattr(rb, f"dT_{f}"), np.interp(t, ri.t, getattr(ri, f"dT_{f}"))
            fm = dict(void=A.face_metrics(mode, f, t, yv, yb),                # void signal: real via vs its voids filled
                      wall=A.face_metrics(mode, f, t, yb, yi),               # wall effect: filled via vs ideal cylinder
                      total=A.face_metrics(mode, f, t, yv, yi))              # what a measurement against the ideal would see
            for k in ("void", "wall", "total"):
                d = {"void": yv - yb, "wall": yb - yi, "total": yv - yi}[k]
                i = int(np.argmax(np.abs(d)))
                fm[k].update(max_abs_diff_mK=float(d[i]) * 1e3, t_max_abs_diff_ms=float(t[i]) * 1e3)
            m["faces"][f] = fm
            npz.update({f"{mode}_{f}_void": yv, f"{mode}_{f}_base": yb, f"{mode}_{f}_ideal": yi})
        npz[f"{mode}_t"] = t
        res["modes"][mode] = m
        log(f"{cid} {mode}: N {N:,} ({nc}x{nth}), {m['n_steps']} steps, {m['wall_s'] / 60:.1f} min | void signal pump h10 {m['faces']['pump']['void']['height_floor10_pct']:+.2f} % "
            f"shape {m['faces']['pump']['void']['shape_pct']:+.2f} % | far h10 {m['faces']['far']['void']['height_floor10_pct']:+.2f} % shape {m['faces']['far']['void']['shape_pct']:+.2f} % "
            f"| wall effect pump shape {m['faces']['pump']['wall']['shape_pct']:+.2f} % far shape {m['faces']['far']['wall']['shape_pct']:+.2f} %")
    res["wall_s"] = time.time() - t_start
    CASES_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CASES_DIR / f"{cid}.npz", **npz)
    jpath.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        make_figure(res)
    except Exception as e:  # noqa: BLE001
        log(f"  [figure failed for {cid}: {e!r}]")
    return res


def run_via_safe(path: Path):
    try:
        return run_via(path)
    except Exception as e:  # noqa: BLE001
        log(f"{via_id(path)} FAILED: {e!r}")
        return None


# ----------------------------------------------------------------------------- outputs
def make_figure(res: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["DejaVu Sans", "Malgun Gothic"]
    plt.rcParams["axes.unicode_minus"] = False
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(CASES_DIR / f"{res['id']}.npz")
    fig, axes = plt.subplots(2, 4, figsize=(20, 8.5))
    for k, (mode, face) in enumerate(A.CONFIG_NO):
        t = d[f"{mode}_t"] * 1e3
        yv, yb, yi = d[f"{mode}_{face}_void"], d[f"{mode}_{face}_base"], d[f"{mode}_{face}_ideal"]
        ax = axes[0, k]
        ax.plot(t, yi, color="grey", lw=1.2, label="이상 원기둥 ⌀80 (2-D)")
        ax.plot(t, yb, "k-", lw=1.2, label="실제 벽, void 채움 (3-D)")
        ax.plot(t, yv, "r--", lw=1.2, label="실제 via (3-D)")
        ax.set_xscale("log"); ax.set_xlim(1e-2, 20); ax.grid(alpha=0.3, which="both"); ax.set_ylabel("ΔT [K]")
        ax.set_title(A.CONFIG_LABEL[(mode, face)]); ax.legend(fontsize=7)
        ax = axes[1, k]
        m = res["modes"][mode]["faces"][face]
        with np.errstate(divide="ignore", invalid="ignore"):
            ax.plot(t, (yv / yb - 1.0) * 100.0, "r-", label=f"void 신호: void/채움 − 1 (모양 {m['void']['shape_pct']:+.2f} %)")
            ax.plot(t, (yb / yi - 1.0) * 100.0, "k-", label=f"벽 효과: 채움/이상 − 1 (모양 {m['wall']['shape_pct']:+.2f} %)")
        ax.axhline(2, color="r", lw=0.6, ls="--"); ax.axhline(-2, color="r", lw=0.6, ls="--"); ax.axhline(0, color="k", lw=0.5)
        ax.set_xscale("log"); ax.set_xlim(1e-2, 20); ax.set_ylim(-30, 30); ax.grid(alpha=0.3, which="both")
        ax.set_xlabel("t [ms]"); ax.set_ylabel("높이 비교 [%]"); ax.legend(fontsize=7)
        if mode == "pulse":
            for a in (axes[0, k], axes[1, k]):
                a.axvline(A.TAU_P * 1e3, color="grey", lw=0.8, ls=":")
    fig.suptitle(f"{res['id']} — {res['group']}: void {res['n_components']}개, 부피비 {res['void_fraction_pct']:.3f} %, 최대 ⌀{res['largest_eq_diam_um']:.1f} µm @ z {res['largest_depth_um']:.0f} µm, "
                 f"벽 반경 {res['wall_radius_um']['min']:.1f}–{res['wall_radius_um']['max']:.1f} µm")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{res['id']}.png", dpi=130); plt.close(fig)


def write_csv(rows: list):
    keys = ["id", "group", "n_components", "void_fraction_pct", "largest_eq_diam_um", "largest_depth_um", "largest_r_center_um", "any_touches_pump_face",
            "any_touches_far_face", "wall_s"]
    fk = ["height_floor10_pct", "height_t_ms", "shape_pct", "shape_t_ms", "max_abs_diff_mK", "peak_base_K"]
    with open(OUT / "cases.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(keys + [f"{A.CONFIG_NO[(m, fc)]}_{kind}_{k}" for m in A.MODES for fc in A.FACES for kind in ("void", "wall", "total") for k in fk]
                   + [f"{m}_n_unknowns" for m in A.MODES] + [f"{m}_wall_min" for m in A.MODES])
        for r in rows:
            w.writerow([r.get(k) for k in keys]
                       + [r["modes"][m]["faces"][fc][kind][k] for m in A.MODES for fc in A.FACES for kind in ("void", "wall", "total") for k in fk]
                       + [r["modes"][m]["n_unknowns"] for m in A.MODES] + [round(r["modes"][m]["wall_s"] / 60, 1) for m in A.MODES])


def _f(x, nd=1):
    return f"{x:+.{nd}f}" if np.isfinite(x) else "–"


def write_summary(rows: list, cal: dict | None):
    lines = ["# CT 비아 — 네 가지 측정 구성 결과 (비교 시뮬레이션 조건, 시간 영역 지표)", "",
             f"작성 {time.strftime('%Y-%m-%d')}. 스크립트 `studies/ct_vias_4config.py`, 수치 `results/ct_vias_4config/cases.csv`, 케이스별 `cases/<id>.json|npz`, 그림 `figs/<id>.png`.", "",
             "## 0. 조건", "",
             "A단계(비교 시뮬레이션) 조건: 구리 k 400, 유리 k 1.1 (소다라임 ρc), 가우시안 펌프 5 µm, 프로브 4 µm 양면, 흡수 CW 10 mW / 펄스 10 µJ × 100 µs, 창 20 ms, 양면 단열. "
             "비아는 CT 복셀 그대로 3-D (실제 벽 단면, void 형상), 기준 = 같은 via 의 void 를 구리로 채운 것 (같은 격자). 이상 원기둥 ⌀80 µm (2-D) 는 벽 효과의 참조. "
             f"3-D 수치: Δz {DZ_3D / UM:g} µm, 펄스 중 Fo {FO_PULSE:g} (2-D 검정 `calibration.json`: 반대면 지표 변화 없음, 펌프면 ③ '끈 직후' 5–8 % 낮음).", ""]
    if cal:
        lines += ["보정 (2-D, ⌀60 원판): " + "; ".join(f"{k}: ③ 끈 직후 ×{v['pump'].get('height_after_pct', {}).get('ratio', float('nan')):.2f}, ③ 모양 ×{v['pump']['shape_pct']['ratio']:.2f}, ④ 모양 ×{v['far']['shape_pct']['ratio']:.2f}"
                                                   for k, v in cal.items() if k.startswith("pulse")), ""]
    lines += ["## 1. void 신호 (실제 via − void 채운 via), 구성별 모양 비교 [%] / 높이 비교 (기준 ≥ 10 %) [%]", "",
              "| via | 그룹 | void 수 | 부피비 [%] | 최대 ⌀ [µm] @ z | ① 모양 / 높이 | ② 모양 / 높이 | ③ 모양 / 높이 | ④ 모양 / 높이 | 판정 (모양 2 %) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        cells, det = [], []
        for m in A.MODES:
            for fc in A.FACES:
                v = r["modes"][m]["faces"][fc]["void"]
                cells.append(f"{_f(v['shape_pct'], 2)} / {_f(v['height_floor10_pct'])}")
                if abs(v["shape_pct"]) >= 2.0:
                    det.append(A.CONFIG_NO[(m, fc)])
        lines.append(f"| {r['id']} | {r['group']} | {r['n_components']} | {r['void_fraction_pct']:.3f} | {r['largest_eq_diam_um']:.1f} @ {r['largest_depth_um']:.0f} | " + " | ".join(cells)
                     + f" | {'보임 ' + ''.join(det) if det else '안 보임'} |")
    lines += ["", "## 2. 벽 효과 (void 채운 실제 via − 이상 원기둥), 모양 비교 [%] / 높이 비교 [%]", "",
              "| via | 벽 반경 min–max [µm] | ① | ② | ③ | ④ |", "|---|---|---|---|---|---|"]
    for r in rows:
        cells = [f"{_f(r['modes'][m]['faces'][fc]['wall']['shape_pct'], 2)} / {_f(r['modes'][m]['faces'][fc]['wall']['height_floor10_pct'])}" for m in A.MODES for fc in A.FACES]
        lines.append(f"| {r['id']} | {r['wall_radius_um']['min']:.1f}–{r['wall_radius_um']['max']:.1f} | " + " | ".join(cells) + " |")
    lines += ["", "## 3. 계산량", "", "| via | CW 미지수 / 분 | 펄스 미지수 / 분 |", "|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['id']} | {r['modes']['cw']['n_unknowns']:,} / {r['modes']['cw']['wall_s'] / 60:.0f} | {r['modes']['pulse']['n_unknowns']:,} / {r['modes']['pulse']['wall_s'] / 60:.0f} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--summary", action="store_true", help="only rebuild cases.csv / summary.md / figures from the caches")
    args = ap.parse_args()
    for p in (OUT, CASES_DIR, FIG_DIR):
        p.mkdir(parents=True, exist_ok=True)
    if args.calibrate:
        calibrate()
        return
    files = via_files()
    if args.only:
        keys = {k.strip().replace("/", "_") for k in args.only.split(",")}
        files = [p for p in files if via_id(p) in keys]
    elif not args.all:
        files = [p for p in files if via_id(p) in SELECTED]
    if not args.summary:
        todo = [p for p in files if not (CASES_DIR / f"{via_id(p)}.json").exists()]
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
    rows = [json.loads((CASES_DIR / f"{via_id(p)}.json").read_text(encoding="utf-8")) for p in files if (CASES_DIR / f"{via_id(p)}.json").exists()]
    rows.sort(key=lambda r: SELECTED.index(r["id"]) if r["id"] in SELECTED else 999)
    cal = json.loads((OUT / "calibration.json").read_text(encoding="utf-8")) if (OUT / "calibration.json").exists() else None
    if args.summary:
        for r in rows:
            make_figure(r)
    write_csv(rows)
    write_summary(rows, cal)
    log(f"summary: {len(rows)} vias -> {OUT / 'summary.md'}")


if __name__ == "__main__":
    main()
