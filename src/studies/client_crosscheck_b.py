"""Client cross-check, phase B (docs/client-crosscheck-plan.md §4): size-depth map of the on-axis flat disc void
(thickness 10 um, diameter 10-60 um, centre depth 20-480 um) under the client's conditions, judged side by side with
(a) the client's 2 % (and 1 %) line on the shape / height comparison of both faces (CW and 100 us pulse) and
(b) our own criteria (docs/cw-void-detection-study-plan.md §6): k_eff |Δk/k| >= 3 σ_k, lock-in phase change >= 3 σ_φ
at the best frequency, ΔT change >= 3 σ_T (single transient), all against the void-free via on the same grid.

Key question (plan §4): does the lock-in phase route, which the client did not consider, change the CW detection limit?

Outputs (results/client_crosscheck/phaseB): cases/<id>.json|npz, cases.csv, limits.csv, figs/*.png, summary.md.
Finished cases are cached by id.  Run from src:   .venv\\Scripts\\python.exe studies\\client_crosscheck_b.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "studies"))

import client_crosscheck as A  # noqa: E402
from ttr_sim import analysis as an  # noqa: E402
from ttr_sim.solver import baseline_config  # noqa: E402
from ttr_sim.transmission import cw_config, frequency_response, lockin_dataset, run_step_response  # noqa: E402

OUT = A.OUT / "phaseB"
CASES_DIR = OUT / "cases"
UM = 1e-6
DIAMS_UM = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
DEPTHS_UM = [20.0, 50.0, 100.0, 250.0, 400.0, 450.0, 480.0]
F_MIN = 50.0
FREQS = np.logspace(math.log10(50), math.log10(2000), 9)
SHELL = (A.R_CU, A.GLASS_CLIENT)
AREA = math.pi * A.R_CU ** 2
RHO_CP = A.CU_CLIENT.rho_cp
# our criterion constants (cw-void-detection-study-plan §6; assumptions)
SIGMA_PHI_DEG = 0.5
SIGMA_T_MK = 6.7
N_SIGMA = 3.0
# the client's size-limit table (deck slide 27 / plan §1), both faces, minimum detectable diameter [um] per depth
CLIENT_LIMITS = {
    "shape2": {20: 32, 50: 55, 100: 55, 250: 53, 400: 55, 450: 55, 480: 32},
    "shape1": {20: 23, 50: 43, 100: 44, 250: 43, 400: 44, 450: 43, 480: 23},
    "height2": {20: 15, 50: 29, 100: 33, 250: 32, 400: 33, 450: 29, 480: 15},
    "height1": {20: 11, 50: 22, 100: 26, 250: 25, 400: 26, 450: 22, 480: 11},
}
# criteria: key -> (label, mode, signal getter [unit of threshold], threshold)
CRITERIA = {
    "pulse_shape2": ("③+④ 모양 비교 ≥ 2 % (비교 시뮬레이션 기본)", "pulse", "shape_both", 2.0),
    "pulse_shape1": ("③+④ 모양 비교 ≥ 1 %", "pulse", "shape_both", 1.0),
    "pulse_height2": ("③+④ 높이 비교 ≥ 2 % (기준 ≥ 10 %)", "pulse", "height_both", 2.0),
    # the client's table is for "both faces used" = the sample measured from both sides: the limit at depth z is the
    # smaller of ours at z and at L - z (pump on the other face); mirrored entries are filled in limits_table
    "pulse_shape2_mirror": ("③+④ 모양 ≥ 2 %, 양면에서 펌핑 (z ↔ L−z 최소)", "pulse", "shape_both", 2.0),
    "pulse_shape1_mirror": ("③+④ 모양 ≥ 1 %, 양면에서 펌핑", "pulse", "shape_both", 1.0),
    "pulse_height2_mirror": ("③+④ 높이 ≥ 2 %, 양면에서 펌핑", "pulse", "height_both", 2.0),
    "cw_shape2": ("①+② 모양 비교 ≥ 2 %", "cw", "shape_both", 2.0),
    "cw_height2": ("①+② 높이 비교 ≥ 2 % (기준 ≥ 10 %)", "cw", "height_both", 2.0),
    "cw_keff": ("CW k_eff |Δk/k| ≥ 3σ_k (우리, 반대면 lock-in)", "cw", "dk_abs", None),
    "cw_phase_far": ("CW 반대면 lock-in |Δφ| ≥ 3σ_φ = 1.5° (우리)", "cw", "dphi_far", N_SIGMA * SIGMA_PHI_DEG),
    "cw_phase_pump": ("CW 펌프면 lock-in |Δφ| ≥ 1.5° (우리)", "cw", "dphi_pump", N_SIGMA * SIGMA_PHI_DEG),
    "cw_dT_far": ("CW 반대면 |ΔT| ≥ 3σ_T = 20 mK (우리, 1회)", "cw", "dT_far", N_SIGMA * SIGMA_T_MK),
    "cw_dT_pump": ("CW 펌프면 |ΔT| ≥ 20 mK (우리, 1회)", "cw", "dT_pump", N_SIGMA * SIGMA_T_MK),
    "pulse_dT_far": ("펄스 반대면 |ΔT| ≥ 20 mK (우리, 1회)", "pulse", "dT_far", N_SIGMA * SIGMA_T_MK),
    "pulse_dT_pump": ("펄스 펌프면 |ΔT| ≥ 20 mK (우리, 1회)", "pulse", "dT_pump", N_SIGMA * SIGMA_T_MK),
}


# ----------------------------------------------------------------------------- reference via (CW, client conditions)
def reference_via() -> dict:
    jpath = CASES_DIR / "reference_cw.json"
    if jpath.exists():
        return json.loads(jpath.read_text(encoding="utf-8"))
    cfg = A.make_config("cw", 250.0, f_min=F_MIN)
    cfg = baseline_config(cfg)
    resp = run_step_response(cfg, store_fields=False)
    fr = frequency_response(cfg, FREQS)
    ds = lockin_dataset(resp, fr, FREQS)
    k = an.invert_tlm(FREQS, ds.H_far, RHO_CP, A.L, AREA, shell=SHELL)["k_eff"]
    mc = an.phase_noise_sensitivity(FREQS, ds.H_far, RHO_CP, A.L, AREA, SHELL, [SIGMA_PHI_DEG], n_trials=400, seed=1)
    out = dict(k_eff=k, sigma_k_pct=mc["rows"][0]["std_rel"] * 100.0, sigma_phi_deg=SIGMA_PHI_DEG, P_abs_mW=resp.P_abs * 1e3,
               R_out_um=float(resp.result.grid.r_faces[-1] / UM), n_cells=int(resp.result.n_cells),
               dT_pump_end_K=float(resp.dT_pump[-1]), dT_far_end_K=float(resp.dT_far[-1]),
               amp_far_mK=(2 / math.pi * resp.P_abs * np.abs(ds.H_far) * 1e3).tolist(),
               amp_pump_mK=(2 / math.pi * resp.P_abs * np.abs(ds.H_pump) * 1e3).tolist(),
               phase_far_deg=np.degrees(np.unwrap(np.angle(ds.H_far))).tolist(), freqs=FREQS.tolist(),
               lockin_source=list(map(str, ds.source)), warnings="; ".join(resp.warnings))
    CASES_DIR.mkdir(parents=True, exist_ok=True)
    jpath.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


# ----------------------------------------------------------------------------- one case
def case_id(mode: str, d_um: float, z_um: float) -> str:
    return f"{mode}_d{d_um:g}_z{z_um:g}"


def _best_phase(dphi, amp):
    ok = amp >= SIGMA_T_MK
    cand = np.where(ok, np.abs(dphi), -1.0)
    i = int(np.argmax(cand)) if ok.any() else int(np.argmax(np.abs(dphi)))
    return float(dphi[i]), float(FREQS[i]), float(amp[i]), bool(ok[i])


def run_case(mode: str, d_um: float, z_um: float) -> dict:
    cid = case_id(mode, d_um, z_um)
    jpath = CASES_DIR / f"{cid}.json"
    if jpath.exists():
        return json.loads(jpath.read_text(encoding="utf-8"))
    extra = dict(f_min=F_MIN) if mode == "cw" else {}
    cfg = A.make_config(mode, z_um, d_um=d_um, **extra)
    t0 = time.perf_counter()
    rv, rb = A.run(cfg), A.run(baseline_config(cfg))
    assert np.array_equal(rv.t, rb.t)
    t = rv.t
    res = dict(id=cid, mode=mode, d_um=d_um, z_um=z_um, n_cells=int(rv.result.n_cells), n_steps=int(rv.result.n_steps),
               R_out_um=float(rv.result.grid.r_faces[-1] / UM), energy_error=float(rv.energy_error), warnings="; ".join(rv.warnings))
    faces = {}
    for f in A.FACES:
        yv, yb = getattr(rv, f"dT_{f}"), getattr(rb, f"dT_{f}")
        m = A.face_metrics(mode, f, t, yv, yb)
        d = yv - yb
        i = int(np.argmax(np.abs(d)))
        m.update(max_abs_diff_mK=float(d[i]) * 1e3, t_max_abs_diff_ms=float(t[i]) * 1e3)
        faces[f] = m
    res["faces"] = faces
    res["shape_both"] = max(abs(faces["pump"]["shape_pct"]), abs(faces["far"]["shape_pct"]))
    res["height_both"] = max(abs(faces["pump"]["height_floor10_pct"]), abs(faces["far"]["height_floor10_pct"]))
    res["dT_far"] = abs(faces["far"]["max_abs_diff_mK"])
    res["dT_pump"] = abs(faces["pump"]["max_abs_diff_mK"])
    npz = dict(t=t, dT_pump=rv.dT_pump, dT_far=rv.dT_far, dT_pump_base=rb.dT_pump, dT_far_base=rb.dT_far)
    if mode == "cw":
        frv, frb = frequency_response(cfg, FREQS), frequency_response(baseline_config(cfg), FREQS)
        dsv, dsb = lockin_dataset(rv, frv, FREQS), lockin_dataset(rb, frb, FREQS)
        kv = an.invert_tlm(FREQS, dsv.H_far, RHO_CP, A.L, AREA, shell=SHELL)["k_eff"]
        kb = an.invert_tlm(FREQS, dsb.H_far, RHO_CP, A.L, AREA, shell=SHELL)["k_eff"]
        res["k_void"], res["k_base"], res["dk_pct"] = kv, kb, (kv / kb - 1.0) * 100.0
        res["dk_abs"] = abs(res["dk_pct"])
        lk = {}
        for f in ("pump", "far"):
            Hv, Hb = getattr(dsv, f"H_{f}"), getattr(dsb, f"H_{f}")
            dphi = np.degrees(np.unwrap(np.angle(Hv))) - np.degrees(np.unwrap(np.angle(Hb)))
            amp_b = 2 / math.pi * rb.P_abs * np.abs(Hb) * 1e3
            damp = (np.abs(Hv) / np.abs(Hb) - 1.0) * 100.0
            bp = _best_phase(dphi, amp_b)
            lk[f] = dict(dphi_deg=dphi.tolist(), damp_pct=damp.tolist(), amp_base_mK=amp_b.tolist(),
                         best_dphi_deg=bp[0], best_f=bp[1], best_amp_mK=bp[2], floor_ok=bp[3],
                         max_damp_pct=float(damp[int(np.argmax(np.abs(damp)))]))
            res[f"dphi_{f}"] = abs(bp[0]) if bp[3] else 0.0
        res["lockin"] = lk
        npz.update(freqs=FREQS, H_far=dsv.H_far, H_pump=dsv.H_pump, H_far_base=dsb.H_far, H_pump_base=dsb.H_pump)
    res["wall_s"] = time.perf_counter() - t0
    CASES_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CASES_DIR / f"{cid}.npz", **npz)
    jpath.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


# ----------------------------------------------------------------------------- limits
def min_diameter(rows: list, key: str, thresh: float) -> dict:
    """Smallest diameter at which signal `key` >= thresh: log-log interpolation between the first bracketing pair
    (the signal of a disc grows with its diameter; near-face sign flips enter through the absolute values)."""
    pts = sorted((r["d_um"], float(r[key])) for r in rows)
    d = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
    above = y >= thresh
    if not above.any():
        return dict(d=float("nan"), state="none", y_max=float(y.max()), note=f"⌀{d[-1]:g} µm 에서 {y[-1]:.2g} < {thresh:.2g}")
    j = int(np.argmax(above))
    if j == 0:
        return dict(d=float(d[0]), state="below_min", note=f"⌀{d[0]:g} µm 에서 이미 {y[0]:.2g} ≥ {thresh:.2g}")
    if y[j - 1] <= 0:
        return dict(d=float(d[j]), state="bracket", note="아래쪽 신호 0")
    ld = np.interp(math.log(thresh), [math.log(y[j - 1]), math.log(y[j])], [math.log(d[j - 1]), math.log(d[j])])
    return dict(d=float(math.exp(ld)), state="interp", bracket=(float(d[j - 1]), float(d[j])), note="")


def limits_table(rows: dict, sigma_k: float) -> dict:
    out = {}
    for ck, (label, mode, key, thresh) in CRITERIA.items():
        if ck.endswith("_mirror"):
            continue
        th = N_SIGMA * sigma_k if thresh is None else thresh
        out[ck] = {}
        for z in DEPTHS_UM:
            rs = [r for r in rows.values() if r["mode"] == mode and r["z_um"] == z]
            out[ck][z] = min_diameter(rs, key, th) if rs else dict(d=float("nan"), state="none", note="")
    L_um = A.L / UM
    for ck in [c for c in CRITERIA if c.endswith("_mirror")]:
        src = out[ck[:-len("_mirror")]]
        out[ck] = {}
        for z in DEPTHS_UM:
            zm = round(L_um - z, 6)
            cands = [src[z]] + ([src[zm]] if zm in src else [])
            cands = [c for c in cands if np.isfinite(c["d"])]
            out[ck][z] = min(cands, key=lambda c: c["d"]) if cands else dict(d=float("nan"), state="none", note="")
    return out


# ----------------------------------------------------------------------------- outputs
def log(msg: str):
    print(msg, flush=True)
    with open(OUT / "run.log", "a", encoding="utf-8") as fh:
        fh.write(time.strftime("%H:%M:%S ") + msg + "\n")


def write_csv(rows: dict):
    keys = ["id", "mode", "d_um", "z_um", "shape_both", "height_both", "dT_pump", "dT_far", "dk_pct", "dphi_pump", "dphi_far",
            "n_cells", "n_steps", "wall_s", "energy_error", "warnings"]
    fkeys = ["height_pct", "height_t_ms", "height_floor10_pct", "shape_pct", "shape_t_ms", "peak_ratio_pct", "max_abs_diff_mK", "t_max_abs_diff_ms"]
    with open(OUT / "cases.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(keys + [f"{face}_{k}" for face in A.FACES for k in fkeys])
        for r in sorted(rows.values(), key=lambda r: (r["mode"], r["z_um"], r["d_um"])):
            w.writerow([r.get(k, "") for k in keys] + [r["faces"][face][k] for face in A.FACES for k in fkeys])


def write_limits_csv(lim: dict):
    with open(OUT / "limits.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["criterion", "label"] + [f"z{z:g}" for z in DEPTHS_UM])
        for ck, (label, *_) in CRITERIA.items():
            w.writerow([ck, label] + [f"{lim[ck][z]['d']:.1f}" if np.isfinite(lim[ck][z]["d"]) else "none" for z in DEPTHS_UM])
        for ck, tab in CLIENT_LIMITS.items():
            w.writerow([f"client_{ck}", "비교 시뮬레이션"] + [tab[int(z)] for z in DEPTHS_UM])


def _lim(v: dict) -> str:
    if not np.isfinite(v["d"]):
        return f"없음 (≤ {DIAMS_UM[-1]:g} µm)"
    s = f"{v['d']:.0f}"
    return s + (" ↓" if v["state"] == "below_min" else "")


def write_summary(rows: dict, lim: dict, ref: dict):
    sigma_k = ref["sigma_k_pct"]
    lines = ["# 비교 시뮬레이션 교차 검증 — B단계 (크기·깊이 지도) 요약", "",
             f"작성 {time.strftime('%Y-%m-%d')}. 스크립트 `studies/client_crosscheck_b.py`, 수치 `phaseB/cases.csv`, `phaseB/limits.csv`, 그림 `phaseB/figs/`.",
             "", "## 0. 조건", "",
             f"A단계와 같은 비교 시뮬레이션 조건 (가우시안 5 µm, 소다라임 ρc, 깊이 = void 중심, 상자 단면). 지름 {', '.join(f'{d:g}' for d in DIAMS_UM)} µm × "
             f"중심 깊이 {', '.join(f'{z:g}' for z in DEPTHS_UM)} µm, 두께 10 µm. CW 는 lock-in 경로를 위해 외곽 껍질을 50 Hz 침투 깊이의 3배로 넓힘 (R_out {ref['R_out_um']:.0f} µm). "
             f"기준 via: k_eff {ref['k_eff']:.1f} W/mK (참값 400), σ_k(σ_φ = 0.5°) = {sigma_k:.3f} % → 3σ_k = {N_SIGMA * sigma_k:.2f} %.",
             "", "## 1. 최소 검출 지름 [µm] — 깊이별", "",
             "| 판정 | " + " | ".join(f"{z:g}" for z in DEPTHS_UM) + " |", "|---|" + "---|" * len(DEPTHS_UM)]
    for ck, tab in CLIENT_LIMITS.items():
        name = {"shape2": "비교 시뮬레이션 모양 2 % (③+④)", "shape1": "비교 시뮬레이션 모양 1 %", "height2": "비교 시뮬레이션 높이 2 %", "height1": "비교 시뮬레이션 높이 1 %"}[ck]
        lines.append(f"| {name} | " + " | ".join(str(tab[int(z)]) for z in DEPTHS_UM) + " |")
    for ck, (label, *_) in CRITERIA.items():
        lines.append(f"| {label} | " + " | ".join(_lim(lim[ck][z]) for z in DEPTHS_UM) + " |")
    lines += ["", "'↓' = 가장 작은 지름(10 µm)에서 이미 판정선 위 (한계는 그 아래). '없음' = 60 µm 까지 판정선 미달. 한계는 이웃 지름 사이 log-log 보간.", "",
              "## 2. 케이스별 신호 (요약: 깊이 250 µm)", "",
              "| 지름 [µm] | ③ 모양 [%] | ④ 모양 [%] | ③ 높이 [%] | ④ 높이 [%] | 펄스 ΔT 펌프/반대 [mK] | ① 모양 | ② 모양 | Δk/k [%] | Δφ 반대면 [°] | Δφ 펌프면 [°] | CW ΔT 펌프/반대 [mK] |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in DIAMS_UM:
        rp, rc = rows.get(case_id("pulse", d, 250.0)), rows.get(case_id("cw", d, 250.0))
        if rp is None or rc is None:
            continue
        fp, fc = rp["faces"], rc["faces"]
        lines.append(f"| {d:g} | {fp['pump']['shape_pct']:+.2f} | {fp['far']['shape_pct']:+.2f} | {fp['pump']['height_floor10_pct']:+.1f} | {fp['far']['height_floor10_pct']:+.1f} | "
                     f"{fp['pump']['max_abs_diff_mK']:+.1f} / {fp['far']['max_abs_diff_mK']:+.1f} | {fc['pump']['shape_pct']:+.2f} | {fc['far']['shape_pct']:+.2f} | "
                     f"{rc['dk_pct']:+.2f} | {rc['lockin']['far']['best_dphi_deg']:+.2f} @ {rc['lockin']['far']['best_f']:.0f} Hz | "
                     f"{rc['lockin']['pump']['best_dphi_deg']:+.2f} @ {rc['lockin']['pump']['best_f']:.0f} Hz | {fc['pump']['max_abs_diff_mK']:+.1f} / {fc['far']['max_abs_diff_mK']:+.1f} |")
    lines += ["", "## 3. 그림", "", "`figs/limits_map.png` 최소 검출 지름 vs 깊이 (비교 시뮬레이션 표와 같은 축), `figs/signals_z*.png` 지름별 신호와 판정선.", ""]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_figures(rows: dict, lim: dict, sigma_k: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["DejaVu Sans", "Malgun Gothic"]
    plt.rcParams["axes.unicode_minus"] = False
    (OUT / "figs").mkdir(parents=True, exist_ok=True)
    z = np.array(DEPTHS_UM)
    # 1. limits map, two panels: client's judgement (reproduced) and ours
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    ax = axes[0]
    ax.plot(z, [CLIENT_LIMITS["shape2"][int(v)] for v in z], "k-o", lw=2, label="비교 시뮬레이션 표: 모양 2 % (③+④)")
    ax.plot(z, [CLIENT_LIMITS["shape1"][int(v)] for v in z], "k--o", lw=1, label="비교 시뮬레이션 표: 모양 1 %")
    ax.plot(z, [CLIENT_LIMITS["height2"][int(v)] for v in z], "k:o", lw=1, label="비교 시뮬레이션 표: 높이 2 %")
    for ck, st, col in (("pulse_shape2_mirror", "-s", "C3"), ("pulse_shape2", "-s", "C6"), ("pulse_shape1_mirror", "--s", "C3"), ("pulse_height2_mirror", ":s", "C1"), ("cw_shape2", "-^", "C0"), ("cw_height2", ":^", "C0")):
        ax.plot(z, [lim[ck][v]["d"] for v in z], st, color=col, label="우리 재현: " + CRITERIA[ck][0])
    ax.set_title("비교 시뮬레이션 판정 (모양·높이 비교)"); ax.set_xlabel("void 중심 깊이 [µm]"); ax.set_ylabel("최소 검출 지름 [µm]")
    ax.set_ylim(0, 65); ax.grid(alpha=0.3); ax.legend(fontsize=7.5)
    ax = axes[1]
    ax.plot(z, [CLIENT_LIMITS["shape2"][int(v)] for v in z], "k-o", lw=2, label="비교 시뮬레이션 표: 모양 2 % (③+④)")
    for ck, st, col in (("cw_keff", "-D", "C2"), ("cw_phase_far", "-v", "C4"), ("cw_phase_pump", "--v", "C4"), ("cw_dT_far", ":x", "C0"), ("cw_dT_pump", ":+", "C0"),
                        ("pulse_dT_far", ":x", "C3"), ("pulse_dT_pump", ":+", "C3")):
        ax.plot(z, [lim[ck][v]["d"] for v in z], st, color=col, label=CRITERIA[ck][0])
    ax.set_title(f"우리 판정 (3σ: σ_φ 0.5°, σ_k {sigma_k:.2f} %, σ_T 6.7 mK)"); ax.set_xlabel("void 중심 깊이 [µm]")
    ax.grid(alpha=0.3); ax.legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(OUT / "figs" / "limits_map.png", dpi=150); plt.close(fig)
    # 2. signals vs diameter at each depth
    for zz in DEPTHS_UM:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
        d = np.array(DIAMS_UM)
        rp = [rows.get(case_id("pulse", v, zz)) for v in d]
        rc = [rows.get(case_id("cw", v, zz)) for v in d]
        if any(r is None for r in rp + rc):
            plt.close(fig); continue
        ax = axes[0]
        ax.plot(d, [abs(r["faces"]["pump"]["shape_pct"]) for r in rp], "-o", color="C3", label="③ 펄스 펌프면 모양")
        ax.plot(d, [abs(r["faces"]["far"]["shape_pct"]) for r in rp], "-s", color="C1", label="④ 펄스 반대면 모양")
        ax.plot(d, [abs(r["faces"]["pump"]["shape_pct"]) for r in rc], "--o", color="C0", label="① CW 펌프면 모양")
        ax.plot(d, [abs(r["faces"]["far"]["shape_pct"]) for r in rc], "--s", color="C9", label="② CW 반대면 모양")
        ax.axhline(2, color="r", lw=0.8, ls="--"); ax.axhline(1, color="r", lw=0.6, ls=":")
        ax.set_yscale("log"); ax.set_ylabel("|모양 비교| [%]"); ax.set_title(f"깊이 {zz:g} µm: 비교 시뮬레이션 지표"); ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
        ax = axes[1]
        ax.plot(d, [r["dk_abs"] for r in rc], "-D", color="C2", label="|Δk/k| (반대면 lock-in)")
        ax.axhline(N_SIGMA * sigma_k, color="C2", lw=0.8, ls="--", label="3σ_k")
        ax.plot(d, [abs(r["lockin"]["far"]["best_dphi_deg"]) for r in rc], "-v", color="C4", label="|Δφ| 반대면 [°]")
        ax.plot(d, [abs(r["lockin"]["pump"]["best_dphi_deg"]) for r in rc], "--v", color="C4", label="|Δφ| 펌프면 [°]")
        ax.axhline(N_SIGMA * SIGMA_PHI_DEG, color="C4", lw=0.8, ls="--", label="3σ_φ")
        ax.set_yscale("log"); ax.set_ylabel("[%] 또는 [°]"); ax.set_title("CW lock-in 지표 (우리)"); ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
        ax = axes[2]
        ax.plot(d, [r["dT_pump"] for r in rc], "--+", color="C0", label="CW 펌프면 |ΔT|")
        ax.plot(d, [r["dT_far"] for r in rc], "--x", color="C0", label="CW 반대면 |ΔT|")
        ax.plot(d, [r["dT_pump"] for r in rp], "-+", color="C3", label="펄스 펌프면 |ΔT|")
        ax.plot(d, [r["dT_far"] for r in rp], "-x", color="C3", label="펄스 반대면 |ΔT|")
        ax.axhline(N_SIGMA * SIGMA_T_MK, color="r", lw=0.8, ls="--", label="3σ_T = 20 mK")
        ax.set_yscale("log"); ax.set_ylabel("|ΔT| 최대 [mK]"); ax.set_title("ΔT 지표 (우리, 1회)"); ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
        for ax in axes:
            ax.set_xlabel("void 지름 [µm]")
        fig.tight_layout(); fig.savefig(OUT / "figs" / f"signals_z{zz:g}.png", dpi=150); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ref = reference_via()
    log(f"reference via: k_eff {ref['k_eff']:.2f}, σ_k {ref['sigma_k_pct']:.3f} %, R_out {ref['R_out_um']:.0f} µm, cells {ref['n_cells']}")
    rows = {}
    plan = [(mode, d, z) for mode in ("cw", "pulse") for z in DEPTHS_UM for d in DIAMS_UM]
    t_start = time.perf_counter()
    for i, (mode, d, z) in enumerate(plan, 1):
        r = run_case(mode, d, z)
        rows[r["id"]] = r
        extra = f" dk {r['dk_pct']:+.2f} % dφ_far {r['lockin']['far']['best_dphi_deg']:+.2f}° dφ_pump {r['lockin']['pump']['best_dphi_deg']:+.2f}°" if mode == "cw" else ""
        log(f"[{i}/{len(plan)}] {r['id']}: {r['wall_s']:.0f} s | shape pump {r['faces']['pump']['shape_pct']:+.2f} far {r['faces']['far']['shape_pct']:+.2f} % | "
            f"height10 pump {r['faces']['pump']['height_floor10_pct']:+.1f} far {r['faces']['far']['height_floor10_pct']:+.1f} % | "
            f"dT pump {r['dT_pump']:.1f} far {r['dT_far']:.1f} mK{extra}")
    lim = limits_table(rows, ref["sigma_k_pct"])
    write_csv(rows); write_limits_csv(lim); make_figures(rows, lim, ref["sigma_k_pct"]); write_summary(rows, lim, ref)
    log(f"done: {len(plan)} cases in {(time.perf_counter() - t_start) / 60:.1f} min -> {OUT / 'summary.md'}")


if __name__ == "__main__":
    main()
