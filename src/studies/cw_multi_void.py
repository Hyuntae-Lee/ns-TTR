"""CW multi-void study (docs/cw-multi-void-study-plan.md): how the arrangement of several voids changes the
transmission signal compared with the sum of the same voids alone.

Unit void: air sphere ⌀25 µm (alone undetectable).  Fixed conditions as in the single-void study (cw_void_detect.py
constants: 10 mW, R 0.6, flat spot, two-face probe, L 500 µm, R_cu 40 µm + glass shell, window 20 ms, Δz 2.5 µm,
lock-in 50 Hz - 2 kHz).  The lock-in is the step-response FFT path for every run, 2-D and 3-D alike; the void-free
reference is solver.baseline_config of the same configuration (same r-z grid, 2-D).

Series (plan §4):
  S  single voids: every void of the multi cases alone (collected automatically, rounded to 0.1 µm in (d, r_off, z);
     the azimuth does not matter for one void) + an on-axis ⌀25 library at z 25..475 (25 µm steps)
  V  stacked on the axis: pair around z 250 with surface gap g = 2.5..80 µm; N = 2..8 voids at pitch 30 µm
  H  side by side at z 250: pair at r_off ±s/2 (s = 27.5..50 µm); ring at r_off 20 with N = 2, 3, 4 (6 breaks the
     geometry rules and is reported as skipped)
  D  diagonal: z 235 at (x/2, θ 0) and z 265 at (x/2, θ π), x = 0..25 µm (stacked -> side by side)
  E  same total volume: ⌀44.5 alone vs 4 × ⌀28.0 stacked (gap 5), ring r_off 22, random (seed 1)
  F  near the faces: stacked pair z 15/45, side-by-side pairs at z 25 (s 30, 40), and the mirror cases z -> L - z
  R  random: 8 × ⌀25, centre depth 50..450, r_off + 12.5 <= 38, surface gap >= 2.5 µm (seeds 1, 2, 3)

Geometry rules (plan §2): r_off + r_half <= 38 µm, every void >= 2.5 µm inside both faces, surface gap between voids
>= 2.5 µm.  Violating cases are skipped and listed.  Cases with the same geometry as an earlier one are aliases.

Superposition ratio = multi-void value / sum of the single-void values (Δk/k, max pump / far ΔT change, R_th); the
ΔT maxima are also compared with the maximum of the summed single-void Δ curves (same time axis).

Outputs (results/cw_multi_void):  cases/<id>.json|npz (cache: finished cases are skipped), run.log, status.md,
runs.csv.  When everything is finished the driver runs studies/cw_multi_void_report.py if it exists.
Run from src:   .venv\\Scripts\\python.exe studies\\cw_multi_void.py [--plan] [--workers N] [--only ID,ID]
"""
from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cw_void_detect as s1  # noqa: E402  (paths, constants, criteria helpers)

from ttr_sim import VoidSpec  # noqa: E402
from ttr_sim import analysis as an  # noqa: E402
from ttr_sim.materials import COPPER, COPPER_C_TR_PROBE  # noqa: E402
from ttr_sim.solver import baseline_config  # noqa: E402
from ttr_sim.solver3d import count_unknowns, fit_resolution, max_unknowns, needs_3d  # noqa: E402
from ttr_sim.transmission import cw_config, lockin_dataset, run_step_response  # noqa: E402

UM, L_UM = s1.UM, s1.L / s1.UM
OUT = s1.SRC / "results" / "cw_multi_void"
CASES = OUT / "cases"
D_UNIT = 25.0
Z_MID = 250.0
WALL_UM = s1.R_HALF_MAX / UM                  # r_off + r_half <= 38 µm
FACE_UM = s1.DZ / UM                          # >= 2.5 µm of copper to either face
GAP_MIN_UM = 2.5                              # surface gap between voids
C_TR = abs(COPPER_C_TR_PROBE)
SERIES = {"S": "단독", "V": "종 배열", "H": "횡 배열", "D": "대각", "E": "같은 총 부피", "F": "면 근처", "R": "무작위"}


# ----------------------------------------------------------------------------- geometry
def void(d: float, z: float, r_off: float = 0.0, theta: float = 0.0) -> dict:
    """One sphere: diameter d, centre depth z, centre radius r_off at azimuth theta [µm, rad]."""
    return dict(d=float(d), z=float(z), r_off=float(r_off), theta=float(theta) if r_off > 0 else 0.0)


def xyz(v: dict) -> tuple:
    return v["r_off"] * math.cos(v["theta"]), v["r_off"] * math.sin(v["theta"]), v["z"]


def single_id(v: dict) -> str:
    return f"S_d{v['d']:.1f}_r{v['r_off']:.1f}_z{v['z']:.1f}"


def single_key(v: dict) -> tuple:
    return round(v["d"], 1), round(v["r_off"], 1), round(v["z"], 1)


def geometry_errors(voids: list) -> list:
    errs = []
    for i, v in enumerate(voids):
        r = 0.5 * v["d"]
        if v["r_off"] + r > WALL_UM + 1e-9:
            errs.append(f"void {i + 1}: r_off + r_half = {v['r_off'] + r:.2f} > {WALL_UM:g} µm")
        if v["z"] - r < FACE_UM - 1e-9 or v["z"] + r > L_UM - FACE_UM + 1e-9:
            errs.append(f"void {i + 1}: z {v['z']:.1f} ± {r:.1f} 가 면에서 {FACE_UM:g} µm 안쪽이 아님")
    for i in range(len(voids)):
        for j in range(i + 1, len(voids)):
            a, b = xyz(voids[i]), xyz(voids[j])
            gap = math.dist(a, b) - 0.5 * (voids[i]["d"] + voids[j]["d"])
            if gap < GAP_MIN_UM - 1e-9:
                errs.append(f"void {i + 1}–{j + 1}: 표면 간격 {gap:.2f} < {GAP_MIN_UM:g} µm")
    return errs


def signature(voids: list) -> tuple:
    return tuple(sorted((round(v["d"], 1), *(round(c, 1) + 0.0 for c in xyz(v))) for v in voids))


def blocked_fraction(voids: list, n: int = 801) -> float:
    """Union of the voids' axial projections (discs) over the copper cross-section π R_cu²."""
    R = s1.R_CU / UM
    x = np.linspace(-R, R, n)
    X, Y = np.meshgrid(x, x)
    rod = X * X + Y * Y <= R * R
    hit = np.zeros_like(rod)
    for v in voids:
        xc, yc, _ = xyz(v)
        hit |= (X - xc) ** 2 + (Y - yc) ** 2 <= (0.5 * v["d"]) ** 2
    return float((hit & rod).sum() / rod.sum())


def random_voids(n: int, d: float, seed: int, z_lo: float = 50.0, z_hi: float = 450.0) -> list:
    """n spheres with centre depth uniform in [z_lo, z_hi], centre uniform over the disc r_off <= 38 - d/2, azimuth
    uniform; a draw that breaks the gap rule is redrawn (sequential rejection, deterministic for a seed)."""
    rng = np.random.default_rng(seed)
    r_max = WALL_UM - 0.5 * d
    out = []
    while len(out) < n:
        for _ in range(10_000):
            v = void(d, round(rng.uniform(z_lo, z_hi), 1), round(r_max * math.sqrt(rng.random()), 1),
                     2.0 * math.pi * rng.random())
            if not geometry_errors(out + [v]):
                out.append(v)
                break
        else:
            raise RuntimeError(f"random_voids: seed {seed} cannot place void {len(out) + 1}")
    return out


def stack(n: int, d: float, pitch: float, z_c: float = Z_MID) -> list:
    return [void(d, z_c + (i - 0.5 * (n - 1)) * pitch) for i in range(n)]


def ring(n: int, d: float, r_off: float, z: float = Z_MID) -> list:
    return [void(d, z, r_off, 2.0 * math.pi * i / n) for i in range(n)]


def pair_h(s: float, z: float = Z_MID, d: float = D_UNIT) -> list:
    return [void(d, z, 0.5 * s, 0.0), void(d, z, 0.5 * s, math.pi)]


def mirror(voids: list) -> list:
    return [dict(v, z=L_UM - v["z"]) for v in voids]


def multi_cases() -> list:
    """(id, series, label, voids) of every multi-void case, in plan order."""
    c = []
    for g in (2.5, 5, 10, 20, 40, 80):
        c.append((f"V_pair_g{g:g}", "V", f"축 위 쌍, 표면 간격 {g:g} µm", stack(2, D_UNIT, D_UNIT + g)))
    for n in (2, 3, 4, 6, 8):
        c.append((f"V_stack_N{n}", "V", f"축 위 {n} 개 적층, 간격 5 µm", stack(n, D_UNIT, 30.0)))
    for s in (27.5, 30, 35, 40, 45, 50):
        c.append((f"H_pair_s{s:g}", "H", f"z 250 나란한 쌍, 중심 간격 {s:g} µm", pair_h(s)))
    for n in (2, 3, 4, 6):
        c.append((f"H_ring_N{n}", "H", f"r_off 20 링 {n} 개", ring(n, D_UNIT, 20.0)))
    for x in (0, 5, 10, 15, 20, 25):
        c.append((f"D_x{x:g}", "D", f"대각 쌍 (z 235/265), 횡 이동 {x:g} µm",
                  [void(D_UNIT, 235.0, 0.5 * x, 0.0), void(D_UNIT, 265.0, 0.5 * x, math.pi)]))
    d4 = round(44.5 / 4.0 ** (1.0 / 3.0), 1)
    c.append(("E_single_d44.5", "E", "구 ⌀44.5 한 개", [void(44.5, Z_MID)]))
    c.append(("E_stack4", "E", f"4 × ⌀{d4:g} 축 위 적층 (간격 5)", stack(4, d4, d4 + 5.0)))
    c.append(("E_ring4", "E", f"4 × ⌀{d4:g} r_off 22 링", ring(4, d4, 22.0)))
    c.append(("E_random4_s1", "E", f"4 × ⌀{d4:g} 무작위 (시드 1)", random_voids(4, d4, 1)))
    near = [("F_pump_stack", "펌프면 쪽 축 위 쌍 z 15/45", stack(2, D_UNIT, 30.0, 30.0)),
            ("F_pump_pair_s30", "펌프면 쪽 나란한 쌍 z 25, s 30", pair_h(30, 25.0)),
            ("F_pump_pair_s40", "펌프면 쪽 나란한 쌍 z 25, s 40", pair_h(40, 25.0))]
    for cid, lab, vs in near:
        c.append((cid, "F", lab, vs))
    for cid, lab, vs in near:
        c.append((cid.replace("pump", "far"), "F", lab.replace("펌프면", "반대면") + " (z ↔ L − z)", mirror(vs)))
    for seed in (1, 2, 3):
        c.append((f"R_N8_s{seed}", "R", f"⌀25 × 8 무작위 (시드 {seed})", random_voids(8, D_UNIT, seed)))
    return c


def build_cases() -> tuple:
    """(cases by id, skipped [(id, label, errors)], aliases {id: same-geometry id}).  Single cases first."""
    multis, skipped, aliases, seen = {}, [], {}, {}
    for cid, ser, lab, vs in multi_cases():
        errs = geometry_errors(vs)
        if errs:
            skipped.append((cid, lab, errs))
            continue
        sig = signature(vs)
        if sig in seen:
            aliases[cid] = seen[sig]
            continue
        seen[sig] = cid
        multis[cid] = dict(id=cid, series=ser, label=lab, voids=vs, singles=[single_id(v) for v in vs])
    singles = {}
    lib = [void(D_UNIT, z) for z in range(25, 476, 25)]
    for v in lib + [v for m in multis.values() for v in m["voids"]]:
        sid = single_id(v)
        if sid not in singles:
            d, r, z = single_key(v)
            singles[sid] = dict(id=sid, series="S", label=f"단독 ⌀{d:g}, r_off {r:g}, z {z:g}", voids=[void(d, z, r)], singles=[sid])
    for m in multis.values():                       # an E case of one void is its own single
        if len(m["voids"]) == 1:
            m["singles"] = [m["id"]]
    for c in list(singles.values()) + list(multis.values()):
        vs = c["voids"]
        c.update(n_voids=len(vs), volume_um3=sum(math.pi * v["d"] ** 3 / 6.0 for v in vs), blocked_frac=blocked_fraction(vs))
    return {**singles, **multis}, skipped, aliases


def void_spec(v: dict) -> VoidSpec:
    r = 0.5 * v["d"]
    return VoidSpec(enabled=True, depth=(v["z"] - r) * UM, thickness=v["d"] * UM, r_half=r * UM, r_center=v["r_off"] * UM,
                    theta=v["theta"], k=s1.K_VOID, shape="ellipse")


def case_config(c: dict):
    specs = [void_spec(v) for v in c["voids"]]
    return fit_resolution(cw_config(void=specs[0], extra_voids=tuple(specs[1:]), f_min=s1.F_MIN, t_end=s1.T_END, dz=s1.DZ))


# ----------------------------------------------------------------------------- one run
def run_case(c: dict) -> dict:
    """Void run and its same-grid void-free reference; every number of cw_void_detect_stage2.run_case2 on the
    step-FFT lock-in path."""
    jpath = CASES / f"{c['id']}.json"
    if jpath.exists():
        return json.loads(jpath.read_text(encoding="utf-8"))
    cfg = case_config(c)
    t0 = time.perf_counter()
    resp = run_step_response(cfg, store_fields=False)
    wall = time.perf_counter() - t0
    ds = lockin_dataset(resp, None, s1.FREQS)
    bresp = run_step_response(baseline_config(cfg), store_fields=False)
    bds = lockin_dataset(bresp, None, s1.FREQS)
    wall_total = time.perf_counter() - t0
    t = resp.t
    assert np.array_equal(t, bresp.t), "void and reference runs must share the time grid"
    is3 = needs_3d(cfg)
    n2d, nth, nun = count_unknowns(cfg) if is3 else (int(resp.result.n_cells), 1, int(resp.result.n_cells))
    res = dict(c)
    res.update(solver=("3-D" if is3 else "2-D"), n_cells_rz=n2d, n_theta=nth, unknowns=nun,
               void_cells_setting=int(cfg.numerics.void_cells), n_steps=int(resp.result.n_steps), wall_s=wall,
               wall_total_s=wall_total, P_abs_mW=resp.P_abs * 1e3, energy_error=float(resp.energy_error),
               energy_error_base=float(bresp.energy_error), lockin_source="step_fft", warnings="; ".join(resp.warnings))
    kv = an.invert_tlm(s1.FREQS, ds.H_far, COPPER.rho_cp, s1.L, s1.A, shell=s1.SHELL)["k_eff"]
    kb = an.invert_tlm(s1.FREQS, bds.H_far, COPPER.rho_cp, s1.L, s1.A, shell=s1.SHELL)["k_eff"]
    res["k_eff"] = {"step_fft": dict(k_void=kv, k_base=kb, dk_pct=(kv / kb - 1.0) * 100.0)}
    res["dk_pct"] = res["k_eff"]["step_fft"]["dk_pct"]
    res["time"] = {f: s1.time_signal(t, getattr(resp, f"dT_{f}"), getattr(bresp, f"dT_{f}"), s1.T_END) for f in s1.FACES}
    res["dRR_1e6"] = {f: dict(max_abs=C_TR * res["time"][f]["max_abs_mK"] * 1e-3 * 1e6,
                              at_tstar=C_TR * res["time"][f]["abs_at_tstar_mK"] * 1e-3 * 1e6) for f in ("pump", "far")}
    ratio_v, ratio_b = resp.dT_far[-1] / resp.dT_pump[-1], bresp.dT_far[-1] / bresp.dT_pump[-1]
    res["ratio_far_pump_tstar"] = dict(base=float(ratio_b), void=float(ratio_v), rel_pct=float((ratio_v / ratio_b - 1.0) * 100.0))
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
    CASES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CASES / f"{c['id']}.npz", t=t, dT_pump=resp.dT_pump, dT_far=resp.dT_far,
                        dT_pump_base=bresp.dT_pump, dT_far_base=bresp.dT_far, freqs=s1.FREQS,
                        H_far=ds.H_far, H_pump=ds.H_pump, H_far_base=bds.H_far, H_pump_base=bds.H_pump, P_abs=resp.P_abs)
    jpath.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


# ----------------------------------------------------------------------------- superposition and criteria
def thresholds() -> dict:
    sk = s1.reference_via()["sigma_k_pct"]["step_fft"]
    return {"k": s1.N_SIGMA * sk, "p": s1.N_SIGMA * s1.SIGMA_T_MK}


def _delta_curves(cid: str) -> dict:
    z = np.load(CASES / f"{cid}.npz")
    return dict(t=z["t"], pump=z["dT_pump"] - z["dT_pump_base"], far=z["dT_far"] - z["dT_far_base"])


def _peak(y: np.ndarray) -> float:
    return float(y[int(np.argmax(np.abs(y)))])


def superposition(r: dict, runs: dict):
    """Ratios multi / Σ singles, or None while a single is missing.  'sum' = Σ of the single values (each at its own
    peak time for ΔT); 'curve' = peak of the summed single Δ curves on the multi case's time axis."""
    if r["n_voids"] < 2 or any(s not in runs for s in r["singles"]):
        return None
    sg = [runs[s] for s in r["singles"]]
    rat = lambda a, b: a / b if b != 0 else float("nan")  # noqa: E731
    out = {}
    sk = sum(s["dk_pct"] for s in sg)
    out["dk"] = dict(multi=r["dk_pct"], sum=sk, ratio=rat(r["dk_pct"], sk))
    rm = r["indicators"]["two_face"]["delta"]
    rs = sum(s["indicators"]["two_face"]["delta"] for s in sg)
    out["R_th"] = dict(multi=rm, sum=rs, ratio=rat(rm, rs))
    m = _delta_curves(r["id"])
    for f in ("pump", "far"):
        acc = np.zeros_like(m["t"])
        for s in r["singles"]:
            d = _delta_curves(s)
            acc += np.interp(m["t"], d["t"], d[f])
        mv = r["time"][f]["max_abs_mK"]
        sv = sum(s["time"][f]["max_abs_mK"] for s in sg)
        cv = _peak(acc) * 1e3
        out[f"dT_{f}"] = dict(multi=mv, sum=sv, ratio=rat(mv, sv), sum_curve=cv, ratio_curve=rat(mv, cv))
    return out


def judge(r: dict, T: dict) -> dict:
    return dict(k=abs(r["dk_pct"]) >= T["k"], p=abs(r["time"]["pump"]["max_abs_mK"]) >= T["p"])


# ----------------------------------------------------------------------------- bookkeeping
def log(msg: str):
    print(msg, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "run.log", "a", encoding="utf-8") as fh:
        fh.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def load_runs() -> dict:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in CASES.glob("*.json")}


def _f(x, fmt=".3f"):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, fmt)


def write_status(cases, skipped, aliases, runs, T, inflight=()):
    done3 = [r for r in runs.values() if r["solver"] == "3-D"]
    lines = ["# CW 다중 void 스터디 진행 상황 (자동 갱신)", "", time.strftime("갱신: %Y-%m-%d %H:%M"), "",
             f"판정: k_eff |Δk/k| ≥ {T['k']:.2f} %, 펌프면 ΔT 변화 ≥ {T['p']:.1f} mK.  "
             f"완료 {len(runs)}/{len(cases)} (3-D {len(done3)}, 3-D 계산 합 {sum(r['wall_total_s'] for r in done3) / 3600:.1f} h), "
             f"실행 중 {', '.join(inflight) if inflight else '없음'}", "",
             "| id | 계열 | void 수 | 솔버 | Δk/k % | 비율 | 펌프 ΔT mK | 비율 (곡선) | 반대 ΔT mK | 비율 (곡선) | R_th 비율 | 판정 k/p | 분 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cid, c in cases.items():
        if c["series"] == "S":
            continue
        r = runs.get(cid)
        if r is None:
            lines.append(f"| {cid} | {c['series']} | {c['n_voids']} | | 대기 | | | | | | | | |")
            continue
        sp = superposition(r, runs) or {}
        g = lambda k, q="ratio": sp.get(k, {}).get(q)  # noqa: E731
        j = judge(r, T)
        lines.append(f"| {cid} | {c['series']} | {c['n_voids']} | {r['solver']} | {r['dk_pct']:+.3f} | {_f(g('dk'))} | "
                     f"{r['time']['pump']['max_abs_mK']:+.2f} | {_f(g('dT_pump', 'ratio_curve'))} | {r['time']['far']['max_abs_mK']:+.2f} | "
                     f"{_f(g('dT_far', 'ratio_curve'))} | {_f(g('R_th'))} | {'O' if j['k'] else '·'}/{'O' if j['p'] else '·'} | "
                     f"{r['wall_total_s'] / 60:.1f} |")
    n_s = sum(1 for c in cases.values() if c["series"] == "S")
    lines += ["", f"단독 케이스: {sum(1 for k in runs if k.startswith('S_'))}/{n_s} 완료", ""]
    if aliases:
        lines += ["같은 기하 (별칭): " + ", ".join(f"{a} = {b}" for a, b in aliases.items()), ""]
    if skipped:
        lines += ["기하 규칙 위반으로 건너뜀:"] + [f"- {cid} ({lab}): {'; '.join(e)}" for cid, lab, e in skipped]
    (OUT / "status.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(cases, runs, T):
    keys = ["id", "series", "n_voids", "solver", "volume_um3", "blocked_frac", "dk_pct", "dk_sum", "dk_ratio",
            "dT_pump_max_mK", "dT_pump_sum", "dT_pump_ratio", "dT_pump_sum_curve", "dT_pump_ratio_curve",
            "dT_far_max_mK", "dT_far_sum", "dT_far_ratio", "dT_far_sum_curve", "dT_far_ratio_curve",
            "dT_diff_max_mK", "R_th_delta", "R_th_ratio", "R_th_rel_pct", "t_int_rel_pct", "t_half_rel_pct",
            "dphi_far_deg", "damp_far_pct", "dphi_pump_deg", "damp_pump_pct", "det_k", "det_p",
            "void_cells", "unknowns", "wall_min"]
    with open(OUT / "runs.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for cid in cases:
            r = runs.get(cid)
            if r is None:
                continue
            sp = superposition(r, runs) or {}
            g = lambda k, q: _f(sp.get(k, {}).get(q), ".4f")  # noqa: E731
            j = judge(r, T)
            ind = r["indicators"]
            w.writerow([cid, r["series"], r["n_voids"], r["solver"], f"{r['volume_um3']:.0f}", f"{r['blocked_frac']:.4f}",
                        f"{r['dk_pct']:.4f}", g("dk", "sum"), g("dk", "ratio"),
                        f"{r['time']['pump']['max_abs_mK']:.3f}", g("dT_pump", "sum"), g("dT_pump", "ratio"),
                        g("dT_pump", "sum_curve"), g("dT_pump", "ratio_curve"),
                        f"{r['time']['far']['max_abs_mK']:.3f}", g("dT_far", "sum"), g("dT_far", "ratio"),
                        g("dT_far", "sum_curve"), g("dT_far", "ratio_curve"),
                        f"{r['time']['diff']['max_abs_mK']:.3f}", f"{ind['two_face']['delta']:.4e}", g("R_th", "ratio"),
                        f"{ind['two_face']['rel_pct']:.4f}", f"{ind['step_intercept']['rel_pct']:.4f}", f"{ind['parker']['rel_pct']:.4f}",
                        f"{r['lockin']['far']['max_dphi_deg']:.4f}", f"{r['lockin']['far']['max_damp_pct']:.4f}",
                        f"{r['lockin']['pump']['max_dphi_deg']:.4f}", f"{r['lockin']['pump']['max_damp_pct']:.4f}",
                        int(j["k"]), int(j["p"]), r["void_cells_setting"], r["unknowns"], f"{r['wall_total_s'] / 60:.2f}"])


# ----------------------------------------------------------------------------- plan / run
def grid_info(c: dict) -> dict:
    cfg = case_config(c)
    is3 = needs_3d(cfg)
    n2d, nth, nun = count_unknowns(cfg)
    return dict(solver="3-D" if is3 else "2-D", n2d=n2d, nth=nth if is3 else 1, unknowns=nun if is3 else n2d,
                void_cells=cfg.numerics.void_cells, over=is3 and nun > max_unknowns(cfg), limit=max_unknowns(cfg))


def plan():
    cases, skipped, aliases = build_cases()
    print(f"cases {len(cases)} (single {sum(c['series'] == 'S' for c in cases.values())}, "
          f"multi {sum(c['series'] != 'S' for c in cases.values())}), skipped {len(skipped)}, aliases {len(aliases)}")
    n3 = {"S": 0, "M": 0}
    for cid, c in cases.items():
        gi = grid_info(c)
        if gi["solver"] == "3-D":
            n3["S" if c["series"] == "S" else "M"] += 1
        vs = "  ".join(f"(⌀{v['d']:g} r{v['r_off']:g} θ{math.degrees(v['theta']):.0f} z{v['z']:g})" for v in c["voids"])
        flag = (" void_cells↓" if gi["void_cells"] < 8 else "") + (" OVER-LIMIT" if gi["over"] else "")
        print(f"{cid:22s} {gi['solver']} rz {gi['n2d']:6d} θ {gi['nth']:3d} unknowns {gi['unknowns']:8d} vc {gi['void_cells']}"
              f"{flag}  blk {c['blocked_frac']:.3f}  {vs}")
    print(f"3-D: single {n3['S']}, multi {n3['M']}")
    for a, b in aliases.items():
        print(f"alias {a} = {b}")
    for cid, lab, e in skipped:
        print(f"SKIP {cid} ({lab}): {'; '.join(e)}")


def _order(c: dict, gi: dict) -> tuple:
    return (gi["solver"] == "3-D", c["series"] != "S", gi["unknowns"])


def main(n_workers: int, only=None):
    cases, skipped, aliases = build_cases()
    T = thresholds()
    runs = load_runs()
    todo = [c for cid, c in cases.items() if cid not in runs and (only is None or cid in only)]
    info = {c["id"]: grid_info(c) for c in todo}
    todo.sort(key=lambda c: _order(c, info[c["id"]]))
    log(f"start: {len(runs)} cached, {len(todo)} to run, thresholds {T}, workers {n_workers}")
    for cid, lab, e in skipped:
        log(f"skip {cid} ({lab}): {'; '.join(e)}")
    write_status(cases, skipped, aliases, runs, T)
    futures = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        while todo or futures:
            while todo and len(futures) < n_workers:
                c = todo.pop(0)
                gi = info[c["id"]]
                futures[ex.submit(run_case, c)] = c["id"]
                log(f"submit {c['id']}  ({gi['solver']}, unknowns {gi['unknowns']}, void_cells {gi['void_cells']})")
            write_status(cases, skipped, aliases, runs, T, list(futures.values()))
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for fu in done:
                cid = futures.pop(fu)
                try:
                    r = fu.result()
                except Exception as e:
                    log(f"FAILED {cid}: {e!r}")
                    continue
                runs[cid] = r
                log(f"done {cid}: Δk/k {r['dk_pct']:+.3f} %  pump ΔT {r['time']['pump']['max_abs_mK']:+.2f} mK  "
                    f"far ΔT {r['time']['far']['max_abs_mK']:+.2f} mK  void run {r['wall_s'] / 60:.1f} min, "
                    f"total {r['wall_total_s'] / 60:.1f} min")
            write_csv(cases, runs, T)
    write_status(cases, skipped, aliases, runs, T)
    write_csv(cases, runs, T)
    log("finished" if only is None else f"finished --only {','.join(only)}")
    rep = Path(__file__).resolve().parent / "cw_multi_void_report.py"
    if only is None and all(cid in runs for cid in cases) and rep.exists():
        log("running the report script")
        subprocess.run([sys.executable, str(rep)], cwd=str(s1.SRC), check=False)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if "--plan" in sys.argv:
        plan()
    else:
        only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
        main(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 2, only)
