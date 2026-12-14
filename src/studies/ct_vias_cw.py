"""CT vias in the CW transmission mode: the CW lock-in / step response of the real TGV vias of
'CT 데이터 - voxels_ml_cu_r1' (voxel material, ttr_sim.voxels), judged with the criteria of the CW void-detection
study (docs/cw-void-detection-study-plan.md: k_eff |Δk/k| >= 3σ_k, pump-face ΔT change >= 3σ_T).

Each via is run twice in 3-D on the same grid: as it is, and with its voids filled with copper
(solver.baseline_config -> VoxelMaterial.filled_copy); every Δ is void - filled.  A 2-D ideal cylinder
(R_cu 40 um, L of the via, no void) under the same conditions gives the reference a measurement would be compared
with (k_eff of the filled real via vs the ideal one = effect of the real tapered wall).

Conditions = the CW void-detection study (cw_config defaults: 10 mW, R 0.6, flat spot 5.48 um, probes 8 um on both
faces, f_min 50 Hz, window 20 ms, dz 2.5 um; lock-in 50 Hz - 2 kHz, 9 points, step-FFT path).  The TLM inversion
uses the nominal via (R_cu 40 um + silica shell), as a measurement would.  The CT rod radius of the model is the
largest copper footprint + 1.5 um (as studies/ct_vias.py); cells between the real wall and R_cu are glass.

Outputs (results/ct_vias_cw): cases/<id>.json|npz, ideal.json|npz, vias.csv, run.log, status.md.
Finished vias are cached (a restart skips them).  After the last via the report script runs by itself.
Run from src:   .venv\\Scripts\\python.exe studies\\ct_vias_cw.py [--only 144619/r1c4,...] [--workers 2] [--no-report]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cw_void_detect as s1  # noqa: E402  (constants, lock-in helpers, criteria)
import ct_vias as ctv  # noqa: E402  (CT files, voxel loading)

from ttr_sim import VoidSpec  # noqa: E402
from ttr_sim import analysis as an  # noqa: E402
from ttr_sim.materials import AIR, COPPER, COPPER_C_TR_PROBE  # noqa: E402
from ttr_sim.solver import baseline_config  # noqa: E402
from ttr_sim.solver3d import count_unknowns, fit_resolution  # noqa: E402
from ttr_sim.transmission import cw_config, lockin_dataset, run_step_response  # noqa: E402

SRC = Path(__file__).resolve().parents[1]
OUT = SRC / "results" / "ct_vias_cw"
CASES = OUT / "cases"
UM = 1e-6
C_TR = abs(COPPER_C_TR_PROBE)


def thresholds() -> dict:
    sk = s1.reference_via()["sigma_k_pct"]["step_fft"]
    return {"k": s1.N_SIGMA * sk, "p": s1.N_SIGMA * s1.SIGMA_T_MK, "sigma_k": sk}


def base_cfg(L: float, R_cu: float = s1.R_CU, void=None, extra=()):
    return cw_config(L=L, R_cu=R_cu, void=void, extra_voids=extra, f_min=s1.F_MIN, t_end=s1.T_END, dz=s1.DZ)


def via_cfg(vx):
    R_cu = float(vx.footprint_radius().max()) + 1.5e-6
    template = VoidSpec(enabled=True, k=s1.K_VOID, rho_cp=AIR.rho_cp, shape="ellipse")
    cfg0 = base_cfg(float(vx.length), R_cu)
    prim, extra = vx.zoning_voids(template, cfg0.numerics.void_cells)
    cfg = base_cfg(float(vx.length), R_cu, prim, extra)
    return fit_resolution(replace(cfg, voxel=vx))


def lockin(resp):
    return lockin_dataset(resp, None, s1.FREQS)


def k_eff(ds):
    return an.invert_tlm(s1.FREQS, ds.H_far, COPPER.rho_cp, s1.L, s1.A, shell=s1.SHELL)["k_eff"]


def ideal(L: float) -> dict:
    """2-D ideal cylinder (R_cu 40 um, no void), same conditions and path; cached per length."""
    tag = f"ideal_L{L * 1e6:.1f}"
    jp = OUT / f"{tag}.json"
    if jp.exists():
        return json.loads(jp.read_text(encoding="utf-8"))
    cfg = base_cfg(L)
    resp = run_step_response(cfg, store_fields=False)
    ds = lockin(resp)
    out = dict(L_um=L * 1e6, k_eff=k_eff(ds), dT_pump_tstar_K=float(resp.dT_pump[-1]), dT_far_tstar_K=float(resp.dT_far[-1]))
    np.savez_compressed(OUT / f"{tag}.npz", t=resp.t, dT_pump=resp.dT_pump, dT_far=resp.dT_far, H_far=ds.H_far, H_pump=ds.H_pump)
    jp.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def run_via(path: Path) -> dict:
    cid = ctv.via_id(path)
    jp = CASES / f"{cid}.json"
    if jp.exists():
        return json.loads(jp.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    vx = ctv.load_via(path)
    cfg = via_cfg(vx)
    nc, nth, N = count_unknowns(cfg)
    resp = run_step_response(cfg, store_fields=False)
    t_void = time.perf_counter() - t0
    bresp = run_step_response(baseline_config(cfg), store_fields=False)
    ds, bds = lockin(resp), lockin(bresp)
    t = resp.t
    assert np.array_equal(t, bresp.t), "void and filled runs must share the time grid"
    ref = ideal(float(vx.length))
    s = vx.summary()
    comps = vx.components()
    res = dict(id=cid, name=vx.name, length_um=vx.length / UM, R_cu_model_um=cfg.geometry.R_cu / UM,
               wall_radius_um=s["wall_radius_um"], n_components=len(comps),
               void_volume_um3=float(sum(c.volume for c in comps) * 1e18),
               largest_eq_diam_um=float(max((c.equivalent_diameter for c in comps), default=0.0) / UM),
               shallowest_um=float(min((c.depth / UM for c in comps), default=float("nan"))),
               deepest_um=float(max((c.z_bottom / UM for c in comps), default=float("nan"))),
               touches_pump_face=any(c.touches_pump_face for c in comps), touches_far_face=any(c.touches_far_face for c in comps),
               touches_wall=any(c.touches_wall for c in comps),
               voids=[dict(z_c_um=c.z_center / UM, r_c_um=c.r_center / UM, eq_diam_um=c.equivalent_diameter / UM,
                           thick_um=c.thickness / UM, r_half_um=c.r_half / UM, volume_um3=c.volume * 1e18) for c in comps],
               unknowns=int(N), n_theta=int(nth), n_steps=int(resp.result.n_steps), wall_void_s=t_void,
               wall_s=time.perf_counter() - t0, P_abs_mW=resp.P_abs * 1e3,
               energy_error=float(resp.energy_error), energy_error_base=float(bresp.energy_error),
               warnings="; ".join(resp.warnings))
    kv, kb = k_eff(ds), k_eff(bds)
    res["k_eff"] = dict(void=kv, filled=kb, ideal=ref["k_eff"], dk_pct=(kv / kb - 1.0) * 100.0,
                        filled_vs_ideal_pct=(kb / ref["k_eff"] - 1.0) * 100.0, void_vs_ideal_pct=(kv / ref["k_eff"] - 1.0) * 100.0)
    res["dk_pct"] = res["k_eff"]["dk_pct"]
    res["time"] = {f: s1.time_signal(t, getattr(resp, f"dT_{f}"), getattr(bresp, f"dT_{f}"), s1.T_END) for f in s1.FACES}
    res["dRR_1e6"] = {f: dict(max_abs=C_TR * res["time"][f]["max_abs_mK"] * 1e3, at_tstar=C_TR * res["time"][f]["abs_at_tstar_mK"] * 1e3)
                      for f in ("pump", "far")}
    res["filled_vs_ideal_tstar_mK"] = dict(pump=(float(bresp.dT_pump[-1]) - ref["dT_pump_tstar_K"]) * 1e3,
                                           far=(float(bresp.dT_far[-1]) - ref["dT_far_tstar_K"]) * 1e3)
    amp_v, amp_b = s1._lockin_amp_mK(ds), s1._lockin_amp_mK(bds)
    ph_v, ph_b = s1._phase_deg(ds), s1._phase_deg(bds)
    lk = {}
    for f in ("pump", "far"):
        dphi = ph_v[f] - ph_b[f]
        damp = (amp_v[f] / amp_b[f] - 1.0) * 100.0
        ip, ia = int(np.argmax(np.abs(dphi))), int(np.argmax(np.abs(damp)))
        lk[f] = dict(dphi_deg=dphi.tolist(), damp_pct=damp.tolist(), amp_base_mK=amp_b[f].tolist(), phase_base_deg=ph_b[f].tolist(),
                     max_dphi_deg=float(dphi[ip]), f_max_dphi=float(s1.FREQS[ip]), amp_at_f_dphi_mK=float(amp_b[f][ip]),
                     max_damp_pct=float(damp[ia]), f_max_damp=float(s1.FREQS[ia]), amp_at_f_damp_mK=float(amp_b[f][ia]))
    res["lockin"] = lk
    av = an.analyze(t, resp.dT_pump, resp.dT_far, resp.P_abs, s1.L, s1.A, COPPER.rho_cp, spot_radius=cfg.laser.w,
                    freqs=s1.FREQS, H_far=ds.H_far, shell=s1.SHELL)
    ab = an.analyze(t, bresp.dT_pump, bresp.dT_far, bresp.P_abs, s1.L, s1.A, COPPER.rho_cp, spot_radius=cfg.laser.w,
                    freqs=s1.FREQS, H_far=bds.H_far, shell=s1.SHELL)
    ind = {}
    for m, (b, v, dlt, rel) in an.void_indicators(ab, av).items():
        ind[m] = dict(key=an.INDICATOR_KEYS[m], base=b, void=v, delta=dlt, rel_pct=rel * 100.0)
    ind["slope_max_K_per_s"] = float(ab["step_intercept"]["slope"])
    res["indicators"] = ind
    T = thresholds()
    res["detect"] = dict(k=abs(res["dk_pct"]) >= T["k"], p=abs(res["time"]["pump"]["max_abs_mK"]) >= T["p"])
    CASES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CASES / f"{cid}.npz", t=t, dT_pump=resp.dT_pump, dT_far=resp.dT_far, dT_pump_base=bresp.dT_pump,
                        dT_far_base=bresp.dT_far, freqs=s1.FREQS, H_far=ds.H_far, H_pump=ds.H_pump, H_far_base=bds.H_far,
                        H_pump_base=bds.H_pump)
    jp.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def run_via_safe(path: Path):
    try:
        return run_via(path), None
    except Exception as e:  # noqa: BLE001
        return None, repr(e)


# ----------------------------------------------------------------------------- bookkeeping
def log(msg: str):
    print(msg, flush=True)
    with open(OUT / "run.log", "a", encoding="utf-8") as fh:
        fh.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def load_all() -> dict:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in CASES.glob("*.json")}


def write_csv(rows: dict):
    keys = ["id", "n_components", "void_volume_um3", "largest_eq_diam_um", "shallowest_um", "deepest_um", "touches_pump_face",
            "wall_R_min_um", "wall_R_mean_um", "dk_pct", "detect_k", "dT_pump_max_mK", "detect_p", "dT_far_max_mK", "dT_diff_max_mK",
            "dRR_pump_1e6", "dphi_far_deg", "f_dphi_far", "R_th_rel_pct", "k_filled", "k_filled_vs_ideal_pct", "unknowns", "wall_min"]
    with open(OUT / "vias.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for r in sorted(rows.values(), key=lambda r: r["id"]):
            bp = s1.best_phase(r["lockin"]["far"], s1.SIGMA_T_MK)
            w.writerow([r["id"], r["n_components"], f"{r['void_volume_um3']:.0f}", f"{r['largest_eq_diam_um']:.1f}", f"{r['shallowest_um']:.1f}",
                        f"{r['deepest_um']:.1f}", r["touches_pump_face"], f"{r['wall_radius_um']['min']:.1f}", f"{r['wall_radius_um']['mean']:.1f}",
                        f"{r['dk_pct']:.4f}", r["detect"]["k"], f"{r['time']['pump']['max_abs_mK']:.3f}", r["detect"]["p"],
                        f"{r['time']['far']['max_abs_mK']:.3f}", f"{r['time']['diff']['max_abs_mK']:.3f}", f"{r['dRR_1e6']['pump']['max_abs']:.3f}",
                        f"{bp['dphi']:.3f}", f"{bp['f']:.0f}", f"{r['indicators']['two_face']['rel_pct']:.3f}", f"{r['k_eff']['filled']:.2f}",
                        f"{r['k_eff']['filled_vs_ideal_pct']:.2f}", r["unknowns"], f"{r['wall_s'] / 60:.1f}"])


def write_status(rows: dict, total: int, failed: list, inflight: int):
    T = thresholds()
    nk = sum(r["detect"]["k"] for r in rows.values())
    np_ = sum(r["detect"]["p"] for r in rows.values())
    hrs = sum(r["wall_s"] for r in rows.values()) / 3600
    lines = ["# CT via CW 시뮬레이션 진행 상황 (자동 갱신)", "", time.strftime("갱신: %Y-%m-%d %H:%M"), "",
             f"완료 {len(rows)} / {total} via (실행 중 {inflight}, 실패 {len(failed)}), 계산 시간 합 {hrs:.1f} h", "",
             f"검출: k_eff (|Δk/k| ≥ {T['k']:.2f} %) {nk} 개, 펌프면 ΔT (≥ {T['p']:.1f} mK) {np_} 개", ""]
    if failed:
        lines += ["실패: " + ", ".join(failed), ""]
    (OUT / "status.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-report", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CASES.mkdir(parents=True, exist_ok=True)
    paths = ctv.via_files()
    if a.only:
        want = {x.strip().replace("/", "_") for x in a.only.split(",")}
        paths = [p for p in paths if ctv.via_id(p) in want]
    rows = load_all()
    todo = [p for p in paths if ctv.via_id(p) not in rows]
    log(f"start: {len(paths)} vias, {len(todo)} to run, workers {a.workers}, thresholds {thresholds()}")
    ideal(500e-6)
    failed = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {}
        queue = list(todo)
        while queue or futs:
            while queue and len(futs) < a.workers:
                p = queue.pop(0)
                futs[ex.submit(run_via_safe, p)] = p
            write_status(rows, len(paths), failed, len(futs))
            done, _ = wait(futs, return_when=FIRST_COMPLETED)
            for fu in done:
                p = futs.pop(fu)
                r, err = fu.result()
                if r is None:
                    failed.append(ctv.via_id(p))
                    log(f"FAILED {ctv.via_id(p)}: {err}")
                    continue
                rows[r["id"]] = r
                log(f"done {r['id']}: N {r['unknowns']:,}  Δk/k {r['dk_pct']:+.3f} %  pump ΔT {r['time']['pump']['max_abs_mK']:+.2f} mK  "
                    f"far ΔT {r['time']['far']['max_abs_mK']:+.2f} mK  k filled/ideal {r['k_eff']['filled_vs_ideal_pct']:+.2f} %  {r['wall_s'] / 60:.1f} min")
            write_csv(rows)
    write_status(rows, len(paths), failed, 0)
    log(f"all vias finished ({len(rows)} done, {len(failed)} failed)")
    if not a.no_report and not a.only:
        rep = SRC / "studies" / "ct_vias_cw_report.py"
        if rep.exists():
            r = subprocess.run([sys.executable, str(rep)], cwd=str(SRC), capture_output=True, text=True, encoding="utf-8")
            log(f"report: exit {r.returncode} {r.stdout.strip()[-300:]} {r.stderr.strip()[-500:]}")
    log("ct_vias_cw finished")


if __name__ == "__main__":
    main()
