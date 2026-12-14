"""Client cross-check, phase C (docs/client-crosscheck-plan.md §5): long-time CW saturation of the via in a glass plate
in air.  Plate radius 50 mm (the client's 10 x 10 cm plate, axisymmetric), convection + radiation h = 6 / 12 / 24 W/(m^2 K)
on both faces and the edge (Geometry.face_h / outer_bc "convective", added for this phase, default off), window 2000 s.

Targets (client deck slides 24-26): pump-face rise 11.9 K at 1 s, saturation 16.3 K, 73 % at 1 s, 90 % at 8 s,
99 % at 52 s (h = 12); after saturation the 60 um disc void changes the pump face by +1.3 % (depth 20 um) and the far
face by -0.18 % (depth 250 um).

Outputs (results/client_crosscheck/phaseC): cases/<id>.json|npz, summary.md, figs/saturation.png.
Run from src:   .venv\\Scripts\\python.exe studies\\client_crosscheck_c.py
"""
from __future__ import annotations

import json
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
from ttr_sim.solver import baseline_config  # noqa: E402
from ttr_sim.transmission import cw_config, run_step_response  # noqa: E402

OUT = A.OUT / "phaseC"
CASES_DIR = OUT / "cases"
UM = 1e-6
R_PLATE = 50e-3                   # m, axisymmetric model of the 10 x 10 cm plate
T_END = 2000.0                    # s
H_VALUES = [6.0, 12.0, 24.0]
H_DEFAULT = 12.0
CLIENT = dict(dT_1s_K=11.9, dT_sat_K=16.3, frac_1s=0.73, t90_s=8.0, t99_s=52.0,
              void20_pump_sat_pct=1.3, void250_far_sat_pct=-0.18, void20_pump_max_pct=11.0, void250_far_max_pct=-4.5)


def make_config(h: float, z_um: float | None = None, dt_growth: float = 1.05):
    """Client conditions (phase A) with the plate in air: both faces and the edge convective, R_out = 50 mm."""
    kw = dict(reflectivity=0.0, L=A.L, R_cu=A.R_CU, pump_radius=A.PUMP_RADIUS, probe_w=A.PROBE_RADIUS, t_end=T_END, dz=A.DZ,
              copper=A.CU_CLIENT, silica=A.GLASS_CLIENT, beam="gaussian", outer="convective", R_out=R_PLATE, face_h=h,
              dt_growth=dt_growth, void=(A.void_spec(z_um) if z_um is not None else None))
    return cw_config(power=A.P_CW, **kw)


def _times(t, y, fracs):
    """First time at which y reaches frac * y_end."""
    return {f: float(np.interp(f * y[-1], y, t)) for f in fracs}


def run_case(h: float, z_um: float | None, dt_growth: float = 1.05) -> dict:
    cid = f"h{h:g}" + (f"_z{z_um:g}" if z_um is not None else "_base") + (f"_g{dt_growth:g}" if dt_growth != 1.05 else "")
    jpath = CASES_DIR / f"{cid}.json"
    if jpath.exists():
        return json.loads(jpath.read_text(encoding="utf-8"))
    cfg = make_config(h, z_um, dt_growth)
    t0 = time.perf_counter()
    rv = run_step_response(cfg, store_fields=False)
    res = dict(id=cid, h=h, z_um=z_um, dt_growth=dt_growth, n_cells=int(rv.result.n_cells), n_steps=int(rv.result.n_steps),
               R_out_um=float(rv.result.grid.r_faces[-1] / UM), energy_error=float(rv.energy_error),
               E_in_J=float(rv.E_in[-1]), E_out_J=float(rv.E_out[-1]), E_stored_J=float(rv.E_stored[-1]), warnings="; ".join(rv.warnings))
    npz = dict(t=rv.t, dT_pump=rv.dT_pump, dT_far=rv.dT_far, E_out=rv.E_out, E_stored=rv.E_stored)
    for face in A.FACES:
        y = getattr(rv, f"dT_{face}")
        ft = _times(rv.t, y, (0.5, 0.73, 0.9, 0.99))
        res[face] = dict(end_K=float(y[-1]), at_1s_K=float(np.interp(1.0, rv.t, y)), frac_1s=float(np.interp(1.0, rv.t, y) / y[-1]),
                         at_20ms_K=float(np.interp(20e-3, rv.t, y)), t50_s=ft[0.5], t73_s=ft[0.73], t90_s=ft[0.9], t99_s=ft[0.99],
                         slope_end_K_per_s=float((y[-1] - y[-2]) / (rv.t[-1] - rv.t[-2])))
    if z_um is not None:
        rb = run_step_response(baseline_config(cfg), store_fields=False)
        assert np.array_equal(rb.t, rv.t)
        npz.update(dT_pump_base=rb.dT_pump, dT_far_base=rb.dT_far)
        for face in A.FACES:
            yv, yb = getattr(rv, f"dT_{face}"), getattr(rb, f"dT_{face}")
            hr = A.height_ratio(rv.t, yv, yb, t_min=A.T_MIN, floor=0.10)
            r = hr["ratio"]
            res[face].update(ratio_end_pct=float(yv[-1] / yb[-1] - 1.0) * 100.0, ratio_max_pct=hr["value"] * 100.0, ratio_max_t_s=hr["t_at"],
                             ratio_at_1s_pct=float(np.interp(1.0, rv.t, np.nan_to_num(r, nan=0.0))) * 100.0,
                             ratio_at_20ms_pct=float(np.interp(20e-3, rv.t, np.nan_to_num(r, nan=0.0))) * 100.0,
                             base_end_K=float(yb[-1]))
    res["wall_s"] = time.perf_counter() - t0
    CASES_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CASES_DIR / f"{cid}.npz", **npz)
    jpath.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def log(msg):
    print(msg, flush=True)
    with open(OUT / "run.log", "a", encoding="utf-8") as fh:
        fh.write(time.strftime("%H:%M:%S ") + msg + "\n")


def write_summary(rows: dict):
    b = rows["h12_base"]
    lines = ["# 비교 시뮬레이션 교차 검증 — C단계 (2000 s 포화, 대류 경계) 요약", "",
             f"작성 {time.strftime('%Y-%m-%d')}. 스크립트 `studies/client_crosscheck_c.py`, 케이스 `phaseC/cases/`, 그림 `phaseC/figs/saturation.png`.", "",
             "## 0. 조건", "",
             f"A단계 비교 시뮬레이션 조건 + 유리판 반지름 {R_PLATE * 1e3:.0f} mm (10 × 10 cm 판의 축대칭 근사), 양면·가장자리 대류+복사 h (`Geometry.face_h`, `outer_bc=\"convective\"`, 이번에 추가, 기본 off), "
             f"주변 온도 고정, 창 {T_END:g} s, Δt 성장 1.05 ({b['n_steps']} 스텝, {b['n_cells']} 셀). 에너지 수지: 흡수 {b['E_in_J']:.3f} J = 저장 {b['E_stored_J']:.3f} + 방출 {b['E_out_J']:.3f} J (오차 {b['energy_error']:.1e}).",
             "", "## 1. 포화 (펌프면, void 없음)", "",
             "| h [W/m²K] | ΔT(1 s) [K] | ΔT(2000 s) [K] | 1 s / 끝 | 50 % 시각 [s] | 90 % [s] | 99 % [s] | 끝 기울기 [K/s] | 반대면 끝 [K] |", "|---|---|---|---|---|---|---|---|---|",
             f"| 비교 시뮬레이션 (h 12) | {CLIENT['dT_1s_K']} | {CLIENT['dT_sat_K']} (포화) | {CLIENT['frac_1s']:.2f} | – | {CLIENT['t90_s']} | {CLIENT['t99_s']} | 0 | – |"]
    for h in H_VALUES:
        r = rows[f"h{h:g}_base"]
        p, f = r["pump"], r["far"]
        lines.append(f"| {h:g} | {p['at_1s_K']:.1f} | {p['end_K']:.1f} | {p['frac_1s']:.2f} | {p['t50_s']:.2g} | {p['t90_s']:.3g} | {p['t99_s']:.3g} | {p['slope_end_K_per_s']:.2e} | {f['end_K']:.1f} |")
    for key in rows:
        if key.endswith("_g1.1"):
            r = rows[key]; p = r["pump"]
            lines.append(f"| 12 (Δt 성장 1.1, {r['n_steps']} 스텝) | {p['at_1s_K']:.1f} | {p['end_K']:.1f} | {p['frac_1s']:.2f} | {p['t50_s']:.2g} | {p['t90_s']:.3g} | {p['t99_s']:.3g} | {p['slope_end_K_per_s']:.2e} | {r['far']['end_K']:.1f} |")
    lines += ["", "## 2. void 효과, 포화 뒤 (h = 12, ⌀60 × 10 µm 원판)", "",
              "| void | 면 | 높이비 최대 [%] (시각) | @ 20 ms | @ 1 s | @ 2000 s (포화) | 비교 시뮬레이션 최대 / 포화 |", "|---|---|---|---|---|---|---|"]
    for z, face, cmax, csat in ((20.0, "pump", CLIENT["void20_pump_max_pct"], CLIENT["void20_pump_sat_pct"]), (250.0, "far", CLIENT["void250_far_max_pct"], CLIENT["void250_far_sat_pct"])):
        r = rows.get(f"h12_z{z:g}")
        if r is None:
            continue
        m = r[face]
        lines.append(f"| 깊이 {z:g} µm | {A.CONFIG_LABEL[('cw', face)]} | {m['ratio_max_pct']:+.1f} ({m['ratio_max_t_s'] * 1e3:.3g} ms) | {m['ratio_at_20ms_pct']:+.2f} | {m['ratio_at_1s_pct']:+.2f} | {m['ratio_end_pct']:+.2f} | {cmax:+g} / {csat:+g} |")
    lines += ["", "## 3. 그림", "", "`figs/saturation.png`: 펌프면·반대면 상승 0.01 ms–2000 s (h 6/12/24), 비교 시뮬레이션 표의 점 (1 s 11.9 K, 포화 16.3 K, 90 % 8 s, 99 % 52 s) 을 같은 축에 표시.", ""]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_figure(rows: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["DejaVu Sans", "Malgun Gothic"]
    plt.rcParams["axes.unicode_minus"] = False
    (OUT / "figs").mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for h, col in zip(H_VALUES, ("C0", "C3", "C2")):
        d = np.load(CASES_DIR / f"h{h:g}_base.npz")
        axes[0].plot(d["t"], d["dT_pump"], color=col, label=f"펌프면 h = {h:g}")
        axes[0].plot(d["t"], d["dT_far"], "--", color=col, label=f"반대면 h = {h:g}")
        y = d["dT_pump"]
        axes[1].plot(d["t"], y / y[-1] * 100.0, color=col, label=f"펌프면 h = {h:g}")
    axes[0].plot([1.0, 2000.0], [CLIENT["dT_1s_K"], CLIENT["dT_sat_K"]], "k*", ms=11, label="비교 시뮬레이션 (h 12): 1 s 11.9 K, 포화 16.3 K")
    axes[1].plot([1.0, CLIENT["t90_s"], CLIENT["t99_s"]], [73, 90, 99], "k*", ms=11, label="비교 시뮬레이션 (h 12): 73 % @ 1 s, 90 % @ 8 s, 99 % @ 52 s")
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlim(1e-5, 2000); ax.grid(alpha=0.3, which="both"); ax.set_xlabel("t [s]"); ax.legend(fontsize=8)
    axes[0].set_ylabel("ΔT [K]"); axes[0].set_title("CW 10 mW 흡수, 유리판 50 mm 공기 중")
    axes[1].set_ylabel("끝값 대비 [%]"); axes[1].set_title("포화 진행 (펌프면)")
    fig.tight_layout(); fig.savefig(OUT / "figs" / "saturation.png", dpi=150); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {}
    for h in H_VALUES:
        r = run_case(h, None)
        rows[r["id"]] = r
        p = r["pump"]
        log(f"{r['id']}: {r['wall_s']:.0f} s, {r['n_cells']} cells, {r['n_steps']} steps | pump 1 s {p['at_1s_K']:.2f} K, end {p['end_K']:.2f} K ({p['frac_1s'] * 100:.0f} % at 1 s), "
            f"t90 {p['t90_s']:.3g} s, t99 {p['t99_s']:.3g} s | far end {r['far']['end_K']:.2f} K | E_out/E_in {r['E_out_J'] / r['E_in_J']:.3f} | err {r['energy_error']:.1e}"
            + (f" | {r['warnings']}" if r["warnings"] else ""))
    r = run_case(H_DEFAULT, None, dt_growth=1.1)
    rows[r["id"]] = r
    log(f"{r['id']}: time-step check, end {r['pump']['end_K']:.3f} K vs {rows['h12_base']['pump']['end_K']:.3f} K")
    for z in (20.0, 250.0):
        r = run_case(H_DEFAULT, z)
        rows[r["id"]] = r
        log(f"{r['id']}: {r['wall_s']:.0f} s | pump max {r['pump']['ratio_max_pct']:+.2f} %, end {r['pump']['ratio_end_pct']:+.2f} % | far max {r['far']['ratio_max_pct']:+.2f} %, end {r['far']['ratio_end_pct']:+.2f} %")
    make_figure(rows)
    write_summary(rows)
    log(f"done -> {OUT / 'summary.md'}")


if __name__ == "__main__":
    main()
