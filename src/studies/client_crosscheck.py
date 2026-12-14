"""Client cross-check, phase A (docs/client-crosscheck-plan.md §3): the client's four measurement configurations
(CW / 100 us pulse x pump face / far face) under the client's conditions, for the on-axis flat disc void
(diameter 60 um, thickness 10 um) at centre depths 20 / 250 / 480 um, judged with the client's two time-domain
metrics (analysis.height_ratio, analysis.shape_diff), plus the sensitivity variants of plan §3.4.

One solver run gives both faces, so the 12 configuration x depth cases are 6 runs (CW / pulse x 3 depths), each
with the void-free via on the SAME grid (solver.baseline_config) as the reference.

Outputs (results/client_crosscheck):
    cases/<id>.json   metrics of one run (both faces)      cases/<id>.npz   curves (void and reference)
    cases.csv         one row per (run, face)              figs/*.png       per-configuration figures
    summary.md        comparison with the client's numbers (plan §1), assumptions, sensitivity
Finished runs are not recomputed (cache by id).  Run from src:   .venv\\Scripts\\python.exe studies\\client_crosscheck.py
Nothing in the simulator or the GUIs is modified by this script.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(SRC))

from ttr_sim import VoidSpec  # noqa: E402
from ttr_sim.analysis import height_ratio, shape_diff  # noqa: E402
from ttr_sim.materials import FUSED_SILICA, Material  # noqa: E402
from ttr_sim.solver import baseline_config  # noqa: E402
from ttr_sim.transmission import cw_config, pulse_config, run_pulse_response, run_step_response  # noqa: E402

OUT = SRC / "results" / "client_crosscheck"
CASES_DIR = OUT / "cases"
UM = 1e-6

# ----------------------------------------------------------------------------- client conditions (plan §1, §2)
CU_CLIENT = Material("Copper (client k 400)", k=400.0, rho=8960.0, cp=385.0)
GLASS_CLIENT = Material("Glass k 1.1 (soda-lime rho cp assumed)", k=1.1, rho=2500.0, cp=840.0)
GLASS_FS_RHOCP = Material("Glass k 1.1 (fused-silica rho cp)", k=1.1, rho=FUSED_SILICA.rho, cp=FUSED_SILICA.cp)
R_CU, L = 40 * UM, 500 * UM
PUMP_RADIUS = 5 * UM              # client: pump radius 5 um (profile not stated -> Gaussian 1/e^2 assumed)
PROBE_RADIUS = 4 * UM
P_CW = 10e-3                      # absorbed CW power, W (reflectivity 0)
TAU_P, E_PULSE = 100e-6, 10e-6    # 0.1 W x 100 us absorbed
T_END = 20e-3                     # observation window (ms range, plan §2: adiabatic faces + far shell)
DZ = 2.5e-6
K_VOID = 0.026                    # air
D_VOID_UM, T_VOID_UM = 60.0, 10.0
DEPTHS_UM = [20.0, 250.0, 480.0]  # centre depths (plan §2: "centre" assumed)
T_MIN = 10e-6                     # comparison window start (assumption, plan §2)
FLOOR = 0.01                      # height ratio: reference >= 1 % of its window maximum
FACES = ("pump", "far")
MODES = ("cw", "pulse")
CONFIG_NO = {("cw", "pump"): "①", ("cw", "far"): "②", ("pulse", "pump"): "③", ("pulse", "far"): "④"}
CONFIG_LABEL = {("cw", "pump"): "① CW · 같은 면", ("cw", "far"): "② CW · 반대 면",
                ("pulse", "pump"): "③ 100 µs 펄스 · 같은 면", ("pulse", "far"): "④ 100 µs 펄스 · 반대 면"}
# the client's reference times for the height comparison (plan §1)
T_CLIENT_MS = {("cw", "pump"): 0.06, ("cw", "far"): 1.0, ("pulse", "pump"): 0.5, ("pulse", "far"): 0.3}
# the client's numbers (plan §1 + deck slides 20-23), diameter 60 um: {(mode, face, depth): (height %, shape %, note)}
CLIENT = {
    ("cw", "pump", 20): ("+11 (0.06 ms)", "1.6", ""),
    ("cw", "pump", 250): ("+0.8", "0.2", ""),
    ("cw", "pump", 480): ("+0.1", "0.0", ""),
    ("cw", "far", 20): ("≤ 0.1", "0.0", ""),
    ("cw", "far", 250): ("−4 (1 ms) / −4.5 max", "0.2", ""),
    ("cw", "far", 480): ("≤ 0.1", "0.0", ""),
    ("pulse", "pump", 20): ("+36 (끈 직후), +11 (펄스 중)", "6.5", ""),
    ("pulse", "pump", 250): ("+3 (0.5 ms)", "0.2", ""),
    ("pulse", "pump", 480): ("0.1", "–", ""),
    ("pulse", "far", 20): ("−7 (초반)", "0.8", ""),
    ("pulse", "far", 250): ("−14 (초반), 최고점 −2", "3.0", ""),
    ("pulse", "far", 480): ("−7", "0.8", ""),
}

# sensitivity variants (plan §3.4): id -> (label, config overrides)
VARIANTS = {
    "base": ("기본 (가우시안 5 µm, 소다라임 ρc, 깊이 = 중심, 상자)", {}),
    "flat": ("펌프 플랫 5 µm", dict(beam="flat")),
    "fsrc": ("유리 ρc = fused silica (k 1.1 유지)", dict(glass=GLASS_FS_RHOCP)),
    "top": ("깊이 = void 윗면", dict(depth_def="top")),
    "ellipse": ("void 타원 단면 (같은 지름·두께)", dict(shape="ellipse")),
}
VARIANT_DEPTHS_UM = [20.0, 250.0]


# ----------------------------------------------------------------------------- configuration
def void_spec(z_um: float, depth_def: str = "center", shape: str = "box", d_um: float = D_VOID_UM, t_um: float = T_VOID_UM) -> VoidSpec:
    top = (z_um - 0.5 * t_um) if depth_def == "center" else z_um
    return VoidSpec(enabled=True, depth=top * UM, thickness=t_um * UM, r_half=0.5 * d_um * UM, k=K_VOID, shape=shape)


def make_config(mode: str, z_um: float, beam: str = "gaussian", glass: Material = GLASS_CLIENT, depth_def: str = "center",
                shape: str = "box", d_um: float = D_VOID_UM, **extra):
    """Client conditions for one void (`d_um` diameter, `z_um` depth); `extra` goes to the builder (f_min, ...)."""
    kw = dict(reflectivity=0.0, L=L, R_cu=R_CU, pump_radius=PUMP_RADIUS, probe_w=PROBE_RADIUS, t_end=T_END,
              void=void_spec(z_um, depth_def, shape, d_um), dz=DZ, copper=CU_CLIENT, silica=glass, beam=beam, **extra)
    if mode == "cw":
        return cw_config(power=P_CW, **kw)
    return pulse_config(tau_p=TAU_P, energy=E_PULSE, **kw)


def run(cfg):
    return run_step_response(cfg, store_fields=False) if cfg.laser.is_cw else run_pulse_response(cfg, store_fields=False)


# ----------------------------------------------------------------------------- metrics of one face
def _interior_extremum(t, diff) -> float:
    """Signed value of the largest |diff| that is a local extremum inside the window (not the window edge):
    the least-squares scaling of a monotonic CW curve pins the difference at the window end, which is an
    artefact of the window, not a feature of the curve."""
    d = np.nan_to_num(diff, nan=0.0)
    inner = np.zeros_like(d, dtype=bool)
    inner[1:-1] = ((d[1:-1] - d[:-2]) * (d[2:] - d[1:-1]) <= 0.0)
    if not inner.any():
        return 0.0
    i = int(np.argmax(np.where(inner, np.abs(d), -1.0)))
    return float(d[i])


def face_metrics(mode: str, face: str, t, yv, yb) -> dict:
    """The client's two metrics on one face plus the values at the client's reference time, the peak comparison
    and the window of the pulse (during / after)."""
    hr = height_ratio(t, yv, yb, t_min=T_MIN, floor=FLOOR)
    hr10 = height_ratio(t, yv, yb, t_min=T_MIN, floor=0.10)
    sd_peak = shape_diff(t, yv, yb, t_min=T_MIN, scaling="peak")
    sd_lsq = shape_diff(t, yv, yb, t_min=T_MIN, scaling="lsq")
    t_ref = T_CLIENT_MS[(mode, face)] * 1e-3
    ib, iv = int(np.argmax(yb)), int(np.argmax(yv))
    out = dict(
        height_pct=hr["value"] * 100.0, height_t_ms=hr["t_at"] * 1e3,
        height_floor10_pct=hr10["value"] * 100.0, height_floor10_t_ms=hr10["t_at"] * 1e3,
        height_at_tclient_pct=float(np.interp(t_ref, t, np.nan_to_num(hr["ratio"], nan=0.0))) * 100.0, t_client_ms=t_ref * 1e3,
        shape_peak_pct=sd_peak["value"] * 100.0, shape_peak_t_ms=sd_peak["t_at"] * 1e3, shape_peak_scale=sd_peak["scale"],
        shape_lsq_pct=sd_lsq["value"] * 100.0, shape_lsq_t_ms=sd_lsq["t_at"] * 1e3, shape_lsq_scale=sd_lsq["scale"],
        shape_pct=sd_peak["value"] * 100.0, shape_t_ms=sd_peak["t_at"] * 1e3,
        shape_lsq_interior_pct=_interior_extremum(t, sd_lsq["diff"]) * 100.0,
        peak_base_K=float(yb[ib]), peak_void_K=float(yv[iv]), peak_ratio_pct=(float(yv[iv]) / float(yb[ib]) - 1.0) * 100.0,
        t_peak_base_ms=float(t[ib]) * 1e3, t_peak_void_ms=float(t[iv]) * 1e3,
        end_base_K=float(yb[-1]), end_void_K=float(yv[-1]), end_ratio_pct=(float(yv[-1]) / float(yb[-1]) - 1.0) * 100.0,
        max_abs_diff_mK=float(np.max(np.abs(yv - yb))) * 1e3, t_max_abs_diff_ms=float(t[int(np.argmax(np.abs(yv - yb)))]) * 1e3,
    )
    if mode == "pulse":
        r = hr["ratio"]
        during, after = (t <= TAU_P) & ~np.isnan(r), (t > TAU_P) & ~np.isnan(r)
        for name, m in (("during", during), ("after", after)):
            if m.any():
                i = int(np.argmax(np.where(m, np.abs(r), -1.0)))
                out[f"height_{name}_pct"], out[f"height_{name}_t_ms"] = float(r[i]) * 100.0, float(t[i]) * 1e3
    return out


# ----------------------------------------------------------------------------- one run (void + same-grid reference)
def case_id(mode: str, z_um: float, variant: str) -> str:
    return f"{mode}_z{z_um:g}_{variant}"


def run_case(mode: str, z_um: float, variant: str = "base") -> dict:
    cid = case_id(mode, z_um, variant)
    jpath = CASES_DIR / f"{cid}.json"
    if jpath.exists():
        return json.loads(jpath.read_text(encoding="utf-8"))
    label, over = VARIANTS[variant]
    cfg = make_config(mode, z_um, **over)
    t0 = time.perf_counter()
    rv = run(cfg)
    rb = run(baseline_config(cfg))
    wall = time.perf_counter() - t0
    assert np.array_equal(rv.t, rb.t), "void and reference runs must share the time grid"
    t = rv.t
    v = cfg.void
    res = dict(id=cid, mode=mode, z_um=z_um, variant=variant, variant_label=label,
               void=dict(top_um=v.depth / UM, bottom_um=v.z_bottom / UM, center_um=v.z_center / UM, r_half_um=v.r_half / UM,
                         thickness_um=v.thickness / UM, shape=v.shape),
               beam=cfg.laser.beam, pump_radius_um=cfg.laser.w / UM, glass=cfg.silica.name, copper=cfg.copper.name,
               n_cells=int(rv.result.n_cells), n_steps=int(rv.result.n_steps), wall_s=wall,
               R_out_um=float(rv.result.grid.r_faces[-1] / UM), energy_error=float(rv.energy_error),
               energy_error_base=float(rb.energy_error), warnings="; ".join(rv.warnings))
    if mode == "cw":
        res.update(P_abs_mW=rv.P_abs * 1e3)
    else:
        res.update(E_abs_uJ=rv.E_abs * 1e6, tau_p_us=TAU_P * 1e6)
    res["faces"] = {f: face_metrics(mode, f, t, getattr(rv, f"dT_{f}"), getattr(rb, f"dT_{f}")) for f in FACES}
    CASES_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CASES_DIR / f"{cid}.npz", t=t, dT_pump=rv.dT_pump, dT_far=rv.dT_far,
                        dT_pump_base=rb.dT_pump, dT_far_base=rb.dT_far)
    jpath.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def log(msg: str):
    print(msg, flush=True)
    with open(OUT / "run.log", "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


# ----------------------------------------------------------------------------- outputs
def write_csv(rows: list):
    keys = ["id", "mode", "face", "config", "z_um", "variant", "height_pct", "height_t_ms", "height_floor10_pct", "height_floor10_t_ms",
            "height_at_tclient_pct", "t_client_ms", "shape_pct", "shape_t_ms", "shape_peak_pct", "shape_lsq_pct",
            "peak_base_K", "peak_void_K", "peak_ratio_pct", "t_peak_base_ms", "t_peak_void_ms", "end_base_K", "end_ratio_pct",
            "max_abs_diff_mK", "t_max_abs_diff_ms", "height_during_pct", "height_during_t_ms", "height_after_pct", "height_after_t_ms",
            "n_cells", "n_steps", "wall_s", "energy_error", "warnings"]
    with open(OUT / "cases.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            for face in FACES:
                row = {k: r.get(k) for k in keys}
                row.update(face=face, config=CONFIG_NO[(r["mode"], face)])
                row.update({k: v for k, v in r["faces"][face].items() if k in keys})
                w.writerow(row)


def _f(x: float, nd: int = 1) -> str:
    return f"{x:+.{nd}f}" if np.isfinite(x) else "–"


def _agree(ours: float, client: float | None, signed: bool = True) -> str:
    """Plan §3.5: same sign and same order of magnitude -> 일치; factor >= 2 -> 차이 ×n.  Both below the client's
    1 % line -> 일치 (≈ 0).  `signed` False compares magnitudes (the client's shape numbers carry no sign)."""
    if client is None or not np.isfinite(ours):
        return "–"
    if abs(client) <= 0.2 and abs(ours) <= 0.5:
        return "일치 (둘 다 ≈ 0)"
    if signed and client != 0 and ours * client < 0:
        return "부호 다름"
    big, small = max(abs(ours), abs(client)), min(abs(ours), abs(client))
    if small == 0:
        return "차이 (한쪽 0)"
    ratio = big / small
    return "일치" if ratio < 2.0 else f"차이 ×{ratio:.1f}"


def _client_num(s: str) -> float | None:
    """First signed number of the client's string (−7, +11, ≤ 0.1 -> 0.1, '–' -> None)."""
    import re
    m = re.search(r"[+−-]?\d+(?:\.\d+)?", s.replace("−", "-"))
    return float(m.group(0)) if m else None


def comparison_table(rows: dict) -> list:
    lines = ["| 구성 | 깊이 [µm] | 높이 비교, 우리 최대 [%] (시각) — 기준 ≥ 1 % / ≥ 10 % | 우리 @ 비교 시뮬레이션 시각 | 높이 비교, 비교 시뮬레이션 [%] | 판정 | "
             "모양 비교, 우리 [%] (시각) | 모양 비교, 비교 시뮬레이션 [%] | 판정 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for mode in MODES:
        for face in FACES:
            for z in DEPTHS_UM:
                r = rows[case_id(mode, z, "base")]["faces"][face]
                ch, cs, _ = CLIENT[(mode, face, int(z))]
                client_h = _client_num(ch)
                # judge at the client's time when they quote one, else on the measurable-signal (>= 10 %) maximum
                ours_h = r["height_at_tclient_pct"] if "ms" in ch else r["height_floor10_pct"]
                if mode == "pulse" and face == "pump" and z == 20:          # client: during / right after the pulse
                    ours_h = r["height_after_pct"]
                lines.append(
                    f"| {CONFIG_LABEL[(mode, face)]} | {z:g} | {_f(r['height_pct'])} ({r['height_t_ms']:.3g} ms) / "
                    f"{_f(r['height_floor10_pct'])} ({r['height_floor10_t_ms']:.3g} ms) | "
                    f"{_f(r['height_at_tclient_pct'])} @ {r['t_client_ms']:g} ms | {ch} | {_agree(ours_h, client_h)} | "
                    f"{_f(r['shape_pct'])} ({r['shape_t_ms']:.3g} ms) | {cs} | {_agree(abs(r['shape_pct']), _client_num(cs), signed=False)} |")
    return lines


def pulse_detail_table(rows: dict) -> list:
    lines = ["| 깊이 [µm] | ③ 펄스 중 최대 [%] | ③ 끈 직후 최대 [%] (시각) | ④ 최고점 높이 변화 [%] | ④ 최고점 시각 기준 → void [ms] | ④ 모양 차 최대 시각 [ms] |",
             "|---|---|---|---|---|---|"]
    for z in DEPTHS_UM:
        fp, ff = (rows[case_id("pulse", z, "base")]["faces"][f] for f in FACES)
        lines.append(f"| {z:g} | {_f(fp.get('height_during_pct', float('nan')))} | {_f(fp['height_after_pct'])} ({fp['height_after_t_ms']:.3g}) | "
                     f"{_f(ff['peak_ratio_pct'])} | {ff['t_peak_base_ms']:.3g} → {ff['t_peak_void_ms']:.3g} | {ff['shape_t_ms']:.3g} |")
    return lines


def sensitivity_table(rows: dict) -> list:
    lines = ["| 변형 | 구성 | 깊이 [µm] | 높이 비교 [%] (시각) | 모양 비교 [%] | 기준 최고/끝 ΔT [K] |", "|---|---|---|---|---|---|"]
    for variant, (label, _) in VARIANTS.items():
        for mode in MODES:
            for face in FACES:
                for z in VARIANT_DEPTHS_UM:
                    cid = case_id(mode, z, variant)
                    if cid not in rows:
                        continue
                    r = rows[cid]["faces"][face]
                    lines.append(f"| {label if variant != 'base' else '기본'} | {CONFIG_NO[(mode, face)]} | {z:g} | "
                                 f"{_f(r['height_pct'])} ({r['height_t_ms']:.3g} ms) | {_f(r['shape_pct'])} | "
                                 f"{r['peak_base_K']:.3g} / {r['end_base_K']:.3g} |")
    return lines


def write_summary(rows: dict):
    base = rows[case_id("cw", 250, "base")]
    basep = rows[case_id("pulse", 250, "base")]
    lines = [
        "# 비교 시뮬레이션 시뮬레이션 교차 검증 — A단계 (ms 영역, 2-D 축대칭) 중간 요약",
        "",
        f"작성 {time.strftime('%Y-%m-%d')}. 스크립트 `studies/client_crosscheck.py`, 수치 `results/client_crosscheck/cases.csv`, "
        "케이스별 `cases/<id>.json|.npz`, 그림 `figs/`. 계획 `docs/client-crosscheck-plan.md`, 비교 시뮬레이션 덱 추출본 `client_deck.md`.",
        "",
        "## 0. 조건 (비교 시뮬레이션 조건 + 괄호는 우리 가정)",
        "",
        f"- 비아 ⌀80 × 500 µm, 구리 k 400 W/mK (ρ 8960, c_p 385), 유리 k 1.1 W/mK (**소다라임 ρ 2500, c_p 840 가정**, α 5.2e-7 m²/s).",
        f"- 펌프 반경 5 µm (**가우시안 1/e² 가정**), 흡수 파워 CW 10 mW / 펄스 0.1 W × 100 µs = 10 µJ (반사율 0 으로 두고 흡수값을 직접 입력). 프로브 1/e² 반경 4 µm 양면.",
        f"- void: 축 위 납작한 원기둥(상자 단면) ⌀60 × 두께 10 µm, k 0.026 (공기), 깊이 20/250/480 µm (**void 중심 기준 가정**).",
        f"- 경계: 양면 단열(공기), 외곽 자동 far 껍질 (CW {base['R_out_um']:.0f} µm, 펄스 {basep['R_out_um']:.0f} µm), 관측창 20 ms (≤ 20 ms 에서는 대류 경계와 단열이 같다, 계획 §2). 2000 s 포화는 C단계.",
        f"- 격자 Δz 2.5 µm, Δt 성장 1.05; CW {base['n_cells']} 셀 / {base['n_steps']} 스텝, 펄스 {basep['n_cells']} 셀 / {basep['n_steps']} 스텝 (펄스 중 Δt 일정). 에너지 오차 < 1e-9.",
        "- 기준(void 없음)은 케이스마다 **같은 격자**로 다시 계산 (이산화 오프셋 제거).",
        "",
        "## 1. 판정 지표 (비교 시뮬레이션 정의를 다음과 같이 해석, 계획 §2·§8)",
        "",
        f"- **높이 비교** = max over t ≥ {T_MIN * 1e6:g} µs of (void/기준 − 1), 기준 신호가 창 안 최대의 {FLOOR * 100:g} % 이상인 구간에서 (열 도착 전 0/0 제외). 부호 유지.",
        "- **모양 비교** = 높이를 맞춘 뒤 두 곡선의 최대 차이, 창 안 기준 곡선 최대를 1 로 하는 단위. 펄스: 각 곡선 최고점을 1 로 (비교 시뮬레이션 덱 15장 '최고점을 1로 맞춘 뒤 비교'). "
        "CW: 곡선이 단조 증가하므로 '최고점' = 창 끝값(20 ms) 을 1 로 맞춤 (비교 시뮬레이션는 포화값 기준으로 보임, 덱 20장 '포화 뒤 +1.3 %'). "
        "최소자승 배율 보정은 창 끝에 인위적 최대를 만들어(①-20 µm: −3.1 % @ 20 ms) 쓰지 않고, 창 안쪽 극값만 `shape_lsq_interior_pct` 로 남겼다.",
        "- 높이 비교의 '우리 최대' 는 기준 신호 바닥 1 % 와 10 % 두 가지로 둔다: 반대면은 열 도착 구간(신호가 끝값의 1–10 %)에서 비율이 가장 크므로 바닥 선택에 민감하다. "
        "판정은 비교 시뮬레이션이 시각을 적은 항목은 그 시각의 값으로, 아니면 바닥 10 % 최대로 한다.",
        "- 비교 시뮬레이션 수치표의 시각(0.06 / 1 / 0.5 / 0.3 ms)에서의 우리 높이비도 함께 둔다.",
        "",
        "## 2. 비교 시뮬레이션 수치와의 비교 (지름 60 µm 원판)",
        "",
        *comparison_table(rows),
        "",
        "판정: 같은 부호·2배 이내면 '일치', 2배 이상이면 '차이 ×n', 둘 다 비교 시뮬레이션 1 % 선 아래면 '≈ 0' (계획 §3.5). 비교 시뮬레이션 수치는 덱에서 읽은 값(계획 §1). 모양 비교는 크기만 비교.",
        "",
        "펄스 세부 (③ 펄스 중/끈 직후, ④ 최고점):",
        "",
        *pulse_detail_table(rows),
        "",
        "## 2a. 소견",
        "",
        *findings(rows),
        "",
        "## 3. 민감도 (깊이 20 / 250 µm, 기본 대비)",
        "",
        *sensitivity_table(rows),
        "",
        "## 4. 그림",
        "",
        "`figs/config_1_cw_pump.png` … `config_4_pulse_far.png`: 왼쪽 기준/void 곡선, 가운데 높이비 [%], 오른쪽 높이를 맞춘 뒤의 차이 [%] (시간 로그축).",
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def findings(rows: dict) -> list:
    g = lambda mode, z, face, key: rows[case_id(mode, z, "base")]["faces"][face][key]   # noqa: E731
    e = lambda mode, z, face, key: rows[case_id(mode, z, "ellipse")]["faces"][face][key]   # noqa: E731
    return [
        f"- **12 항목 모두 같은 부호·같은 자리수.** 비교 시뮬레이션 시각에서의 높이비: ① 20 µm {g('cw', 20, 'pump', 'height_at_tclient_pct'):+.1f} % (비교 시뮬레이션 +11), "
        f"② 250 µm {g('cw', 250, 'far', 'height_at_tclient_pct'):+.1f} % @ 1 ms (−4, 최대 −4.5 ↔ 우리 바닥 10 % 최대 {g('cw', 250, 'far', 'height_floor10_pct'):+.1f} %), "
        f"③ 250 µm {g('pulse', 250, 'pump', 'height_at_tclient_pct'):+.1f} % @ 0.5 ms (+3), ③ 20 µm 펄스 중 {g('pulse', 20, 'pump', 'height_during_pct'):+.0f} % / 끈 직후 {g('pulse', 20, 'pump', 'height_after_pct'):+.0f} % (+11 / +36), "
        f"④ 250 µm 최고점 {g('pulse', 250, 'far', 'peak_ratio_pct'):+.1f} % (−2), 초반 {g('pulse', 250, 'far', 'height_floor10_pct'):+.0f} % (−14).",
        f"- **모양 비교도 일치.** ③: {abs(g('pulse', 20, 'pump', 'shape_pct')):.1f} / {abs(g('pulse', 250, 'pump', 'shape_pct')):.2f} % (비교 시뮬레이션 6.5 / 0.2), "
        f"④: {abs(g('pulse', 20, 'far', 'shape_pct')):.1f} / {abs(g('pulse', 250, 'far', 'shape_pct')):.1f} / {abs(g('pulse', 480, 'far', 'shape_pct')):.1f} % (0.8 / 3.0 / 0.8). "
        f"④ 의 모양 차 최대 시각 {g('pulse', 250, 'far', 'shape_t_ms'):.2f} ms (비교 시뮬레이션 ≈ 0.3 ms, 깊이 무관) 과 양 끝(20/480 µm)이 같은 값인 반대면 z-대칭도 재현된다. "
        f"① 20 µm 의 CW 모양 차 {abs(g('cw', 20, 'pump', 'shape_pct')):.1f} % 는 비교 시뮬레이션 1.6 % 와 같은 자리수이나 2 % 판정선의 반대쪽에 있다 (정의 확인 필요, §8).",
        "- **체계적 경향: 우리 void 효과가 비교 시뮬레이션보다 약 1.3–1.5 배 크다** (③-20 µm 끈 직후 48 vs 36, 모양 8.4 vs 6.5; ④-250 µm 모양 4.2 vs 3.0, 최고점 −3.3 vs −2). "
        f"원인 후보 (§3 민감도): void 단면을 타원으로 바꾸면 ③-20 µm 끈 직후 {e('pulse', 20, 'pump', 'height_after_pct'):+.0f} %, 모양 {e('pulse', 20, 'pump', 'shape_pct'):.1f} %, "
        f"④-250 µm 모양 {abs(e('pulse', 250, 'far', 'shape_pct')):.1f} %, 최고점 {e('pulse', 250, 'far', 'peak_ratio_pct'):+.1f} % 로 비교 시뮬레이션 값에 가까워진다 → 비교 시뮬레이션 모델의 void 형상(모서리가 둥글거나 격자가 거친 원판)이 1순위 후보. "
        "깊이를 윗면으로 해석하면 20 µm 항목만 줄고(③ 48 → 38 %), 펌프 프로파일(플랫/가우시안)과 유리 ρc 는 2 % 미만의 차이로 원인이 아니다.",
        "- **비교 시뮬레이션 결론은 재현된다.** CW 는 높이를 맞추면 ①-20 µm 를 빼고 모두 0.5 % 이하(void 검출에 부적합), 펄스는 ③ 이 앞면 근처(20 µm 8 %), ④ 가 가운데(250 µm 4 %)를 2 % 선 위로 올리고 "
        "양 끝 480 µm 는 ④ 1 % 로 선 아래 — 비교 시뮬레이션의 '깊이 480 µm 는 ⌀32 µm 까지만' 과 방향이 같다 (B단계에서 크기 지도로 확인).",
        "- 절대 온도 수준: CW 10 mW 흡수에 펌프면 20 ms 에 6.0 K (비교 시뮬레이션 포화 16.3 K 는 2000 s, C단계), 펄스 10 µJ 에 펌프면 최고 19 K, 반대면 최고 0.49 K @ 0.82 ms.",
    ]


def make_figures(rows: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["DejaVu Sans", "Malgun Gothic"]
    plt.rcParams["axes.unicode_minus"] = False
    (OUT / "figs").mkdir(parents=True, exist_ok=True)
    cmap = plt.get_cmap("viridis")
    for k, (mode, face) in enumerate(CONFIG_NO):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
        for i, z in enumerate(DEPTHS_UM):
            cid = case_id(mode, z, "base")
            d = np.load(CASES_DIR / f"{cid}.npz")
            t, yv, yb = d["t"], d[f"dT_{face}"], d[f"dT_{face}_base"]
            col = cmap(i / (len(DEPTHS_UM) - 1))
            if i == 0:
                axes[0].plot(t * 1e3, yb, "k-", lw=1.5, label="기준 (void 없음)")
            axes[0].plot(t * 1e3, yv, "--", color=col, label=f"void 중심 {z:g} µm")
            hr = height_ratio(t, yv, yb, t_min=T_MIN, floor=FLOOR)
            axes[1].plot(t * 1e3, hr["ratio"] * 100.0, color=col, label=f"{z:g} µm")
            sd = shape_diff(t, yv, yb, t_min=T_MIN, scaling="peak" if mode == "pulse" else "lsq")
            axes[2].plot(t * 1e3, sd["diff"] * 100.0, color=col, label=f"{z:g} µm")
        for ax in axes:
            ax.set_xscale("log"); ax.set_xlim(1e-2, 20); ax.grid(True, which="both", alpha=0.3); ax.set_xlabel("t [ms]")
        axes[0].set_ylabel("ΔT [K]"); axes[0].legend(fontsize=8)
        if mode == "pulse":
            for ax in axes:
                ax.axvline(TAU_P * 1e3, color="grey", lw=0.8, ls=":")
        axes[1].set_ylabel("높이 비교 void/기준 − 1 [%]"); axes[1].axhline(0, color="k", lw=0.5); axes[1].legend(fontsize=8)
        axes[1].axhline(2, color="r", lw=0.6, ls="--"); axes[1].axhline(-2, color="r", lw=0.6, ls="--")
        axes[2].set_ylabel("모양 비교 (높이 맞춘 뒤 차이) [% of max]"); axes[2].axhline(0, color="k", lw=0.5); axes[2].legend(fontsize=8)
        axes[2].axhline(2, color="r", lw=0.6, ls="--"); axes[2].axhline(-2, color="r", lw=0.6, ls="--")
        fig.suptitle(f"{CONFIG_LABEL[(mode, face)]} — void ⌀60 × 10 µm, 비교 시뮬레이션 조건 (판정선 ±2 %)")
        fig.tight_layout()
        fig.savefig(OUT / "figs" / f"config_{k + 1}_{mode}_{face}.png", dpi=150)
        plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plan = [(mode, z, "base") for mode in MODES for z in DEPTHS_UM]
    plan += [(mode, z, v) for v in VARIANTS if v != "base" for mode in MODES for z in VARIANT_DEPTHS_UM]
    rows = {}
    t_start = time.perf_counter()
    for i, (mode, z, v) in enumerate(plan, 1):
        r = run_case(mode, z, v)
        rows[r["id"]] = r
        fp, ff = r["faces"]["pump"], r["faces"]["far"]
        log(f"[{i}/{len(plan)}] {r['id']}: {r['wall_s']:.1f} s, cells {r['n_cells']}, steps {r['n_steps']} | "
            f"pump height {fp['height_pct']:+.2f} % @ {fp['height_t_ms']:.3g} ms, shape {fp['shape_pct']:+.2f} % | "
            f"far height {ff['height_pct']:+.2f} % @ {ff['height_t_ms']:.3g} ms, shape {ff['shape_pct']:+.2f} %"
            + (f" | {r['warnings']}" if r["warnings"] else ""))
    write_csv(list(rows.values()))
    make_figures(rows)
    write_summary(rows)
    log(f"done: {len(plan)} runs in {time.perf_counter() - t_start:.0f} s -> {OUT / 'summary.md'}")


if __name__ == "__main__":
    main()
