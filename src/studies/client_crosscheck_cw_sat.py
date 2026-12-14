"""CW size-depth limits with the SATURATION normalisation (client's basis): every CW case of phase B (disc ⌀10–60 µm x
centre depth 20–480 µm, thickness 10 µm) rerun over 2000 s with the convective plate boundary of phase C (h 12 W/m²K,
plate radius 50 mm, absorbed 10 mW), baseline on the same grid.  Shape comparison = both curves scaled to their 2000 s
end value = 1, window t ≥ 10 µs; height comparison = void/base − 1 where the reference is ≥ 10 % of its window maximum
(now over 2000 s instead of 20 ms).  Judgement lines 2 % / 1 %, log-log interpolation (client_crosscheck_b.min_diameter).

Nothing existing is overwritten: cases go to results/client_crosscheck/phaseC/cw_sat/cases, the table to
phaseC/limits_cw_saturation.csv, the answer to phaseC/answer_cw_saturation.md.  Solver untouched.
Run from src:   .venv\\Scripts\\python.exe studies\\client_crosscheck_cw_sat.py
"""
from __future__ import annotations

import csv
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
import client_crosscheck_b as B  # noqa: E402
import client_crosscheck_c as C  # noqa: E402
from ttr_sim.analysis import height_ratio, shape_diff  # noqa: E402
from ttr_sim.solver import baseline_config  # noqa: E402
from ttr_sim.transmission import cw_config, run_step_response  # noqa: E402

OUT = C.OUT / "cw_sat"
CASES_DIR = OUT / "cases"
H = C.H_DEFAULT
T_END = C.T_END
L_UM = A.L / 1e-6
Z = B.DEPTHS_UM
D = B.DIAMS_UM
METRICS = {"shape2": ("shape", 2.0), "shape1": ("shape", 1.0), "height2": ("height", 2.0), "height1": ("height", 1.0)}
MLABEL = {"shape2": "모양 비교 2 %", "shape1": "모양 비교 1 %", "height2": "높이 비교 2 %", "height1": "높이 비교 1 %"}
FACE_NO = {"pump": "①", "far": "②"}


def make_config(d_um: float, z_um: float):
    kw = dict(reflectivity=0.0, L=A.L, R_cu=A.R_CU, pump_radius=A.PUMP_RADIUS, probe_w=A.PROBE_RADIUS, t_end=T_END, dz=A.DZ,
              copper=A.CU_CLIENT, silica=A.GLASS_CLIENT, beam="gaussian", outer="convective", R_out=C.R_PLATE, face_h=H,
              void=A.void_spec(z_um, d_um=d_um))
    return cw_config(power=A.P_CW, **kw)


def face_metrics(t, yv, yb) -> dict:
    sd = shape_diff(t, yv, yb, t_min=A.T_MIN, t_max=T_END, scaling="peak")
    hr = height_ratio(t, yv, yb, t_min=A.T_MIN, floor=0.10)                         # window = whole 2000 s
    hr20 = height_ratio(t, yv, yb, t_min=A.T_MIN, t_max=20e-3, floor=0.10)          # the 20 ms window of phase B
    sd20 = shape_diff(t, yv, yb, t_min=A.T_MIN, t_max=20e-3, scaling="peak")
    return dict(shape_pct=sd["value"] * 100.0, shape_t_ms=sd["t_at"] * 1e3,
                height_pct=hr["value"] * 100.0, height_t_ms=hr["t_at"] * 1e3,
                height20_pct=hr20["value"] * 100.0, shape20_pct=sd20["value"] * 100.0,
                end_ratio_pct=(float(yv[-1]) / float(yb[-1]) - 1.0) * 100.0, end_base_K=float(yb[-1]))


def run_case(d_um: float, z_um: float) -> dict:
    cid = f"cw_d{d_um:g}_z{z_um:g}"
    jp = CASES_DIR / f"{cid}.json"
    if jp.exists():
        return json.loads(jp.read_text(encoding="utf-8"))
    cfg = make_config(d_um, z_um)
    t0 = time.perf_counter()
    rv = run_step_response(cfg, store_fields=False)
    rb = run_step_response(baseline_config(cfg), store_fields=False)
    assert np.array_equal(rv.t, rb.t)
    res = dict(id=cid, d_um=d_um, z_um=z_um, n_cells=int(rv.result.n_cells), n_steps=int(rv.result.n_steps), wall_s=time.perf_counter() - t0,
               energy_error=float(rv.energy_error), warnings="; ".join(rv.warnings),
               faces={f: face_metrics(rv.t, getattr(rv, f"dT_{f}"), getattr(rb, f"dT_{f}")) for f in A.FACES})
    CASES_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CASES_DIR / f"{cid}.npz", t=rv.t, dT_pump=rv.dT_pump, dT_far=rv.dT_far, dT_pump_base=rb.dT_pump, dT_far_base=rb.dT_far)
    jp.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def mirror(z):
    return round(L_UM - z, 6)


def limits(rows: dict, key_suffix: str = "") -> dict:
    """{(metric, row): {z: (d, source)}} for rows ①, ②, 앞면만, 양면.  key_suffix "20" uses the 20 ms-window metrics."""
    out = {}
    for mk, (kind, th) in METRICS.items():
        key = f"{kind}{key_suffix}_pct"
        base = {}
        for f, no in FACE_NO.items():
            base[no] = {z: B.min_diameter([dict(d_um=d, v=abs(rows[(d, z)]["faces"][f][key])) for d in D], "v", th)["d"] for z in Z}
        for no in ("①", "②"):
            out[(mk, no)] = {z: (base[no][z], no) for z in Z}
        front = {}
        for z in Z:
            c = [(base[no][z], no) for no in ("①", "②") if np.isfinite(base[no][z])]
            front[z] = min(c) if c else (float("nan"), "–")
        out[(mk, "앞면만(①+②)")] = front
        both = {}
        for z in Z:
            c = [front[z]] + ([(front[mirror(z)][0], front[mirror(z)][1] + "뒤")] if mirror(z) in front else [])
            c = [x for x in c if np.isfinite(x[0])]
            both[z] = min(c) if c else (float("nan"), "–")
        out[(mk, "양면(①+②, z↔L−z 최소)")] = both
    return out


ROWS = ["①", "②", "앞면만(①+②)", "양면(①+②, z↔L−z 최소)"]


def cell(v, src, with_src):
    if not np.isfinite(v):
        return "60 넘음"
    return f"{v:.0f}" + (f" ({src})" if with_src else "")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {}
    t0 = time.perf_counter()
    for z in Z:
        for d in D:
            r = run_case(d, z)
            rows[(d, z)] = r
            print(f"{r['id']}: {r['wall_s']:.1f} s, {r['n_steps']} steps | ① shape {r['faces']['pump']['shape_pct']:+.2f} (20 ms basis {r['faces']['pump']['shape20_pct']:+.2f}) "
                  f"height {r['faces']['pump']['height_pct']:+.2f} | ② shape {r['faces']['far']['shape_pct']:+.2f} height {r['faces']['far']['height_pct']:+.2f}", flush=True)
    print(f"runs: {(time.perf_counter() - t0) / 60:.1f} min")
    lim = limits(rows)
    lim20 = limits(rows, "20")                      # same curves, 20 ms window (check against phase B)
    # previous (phase B, 20 ms basis) table for the comparison
    prev = {}
    with open(B.OUT / "limits_by_method.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            prev[(r["metric"], r["method"])] = r
    # ---- CSV
    csv_path = C.OUT / "limits_cw_saturation.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["metric", "method"] + [f"z{z:g}_um" for z in Z] + [f"z{z:g}_source" for z in Z] + [f"z{z:g}_changed_vs_20ms" for z in Z])
        for mk in METRICS:
            for m in ROWS:
                vals = [lim[(mk, m)][z][0] for z in Z]
                ch = []
                for z, v in zip(Z, vals):
                    pm = {"①": "①", "②": "②"}.get(m)
                    old = prev.get((MLABEL[mk], pm), {}).get(f"z{z:g}_um") if pm else None
                    if old is None:
                        ch.append("")
                    else:
                        oldv = float("nan") if old == "60 넘음" else float(old)
                        ch.append("" if (np.isnan(v) and np.isnan(oldv)) or (np.isfinite(v) and np.isfinite(oldv) and abs(v - oldv) < 0.5) else f"20ms: {old}")
                w.writerow([MLABEL[mk], m] + [("60 넘음" if not np.isfinite(v) else f"{v:.1f}") for v in vals] + [lim[(mk, m)][z][1] for z in Z] + ch)
    # ---- answer markdown
    lines = ["# CW 한계 — 포화값 기준 (2000 s, h 12 W/m²K, 판 50 mm) 답변", "",
             f"작성 {time.strftime('%Y-%m-%d')}. 스크립트 `studies/client_crosscheck_cw_sat.py`; 케이스 `results/client_crosscheck/phaseC/cw_sat/cases/cw_d{{d}}_z{{z}}.json|npz` "
             f"(42 케이스, 각각 같은 격자의 기준 포함, 총 {(time.perf_counter() - t0) / 60:.1f} 분); 표 `phaseC/limits_cw_saturation.csv`. 솔버 미수정, 기존 파일 미변경.", "",
             "기준: CW 2000 s 런(C단계 설정), 모양 비교 = void·기준을 각각 2000 s 끝값 = 1 로 맞춘 뒤 최대 차 (t ≥ 10 µs, `shape_diff(scaling=\"peak\", t_min=10e-6, t_max=2000)`), "
             "높이 비교 = 기준 신호가 2000 s 창 최대의 10 % 이상인 구간의 최대 void/기준 − 1, 판정선 2 % / 1 %, log-log 보간 (`client_crosscheck_b.min_diameter`).", "",
             "## 1. 방법별 최소 검출 지름 [µm] — 포화값 기준", ""]
    for mk in METRICS:
        lines += [f"**{MLABEL[mk]}**", "", "| 방법 | " + " | ".join(f"{z:g}" for z in Z) + " |", "|---|" + "---|" * len(Z)]
        for m in ROWS:
            src = m.startswith("앞면") or m.startswith("양면")
            cells = []
            for z in Z:
                v, s = lim[(mk, m)][z]
                txt = cell(v, s, src)
                pm = m if m in ("①", "②") else None
                if pm:
                    old = prev.get((MLABEL[mk], pm), {}).get(f"z{z:g}_um")
                    if old is not None:
                        oldv = float("nan") if old == "60 넘음" else float(old)
                        same = (np.isnan(v) and np.isnan(oldv)) or (np.isfinite(v) and np.isfinite(oldv) and abs(v - oldv) < 0.5)
                        if not same:
                            txt += f" **(20 ms: {old if old == '60 넘음' else f'{oldv:.0f}'})**"
                cells.append(txt)
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["굵은 괄호 = 20 ms 기준(`phaseB/limits_by_method.csv`)과 달라진 칸 (0.5 µm 이상). 양면 행의 출처 '①뒤/②뒤' = 뒷면에서 펌핑 (z → 500 − z).", "",
              "검증: 같은 2000 s 곡선을 20 ms 창으로 잘라 계산한 한계(`shape20_pct`, `height20_pct`)가 B단계 표와 맞는지 —", ""]
    for mk in ("shape2", "height2"):
        for no in ("①", "②"):
            cur = [lim20[(mk, no)][z][0] for z in Z]
            old = [prev.get((MLABEL[mk], no), {}).get(f"z{z:g}_um") for z in Z]
            lines.append(f"- {MLABEL[mk]} {no}: 2000 s 곡선의 20 ms 창 " + "/".join("60↑" if not np.isfinite(v) else f"{v:.0f}" for v in cur)
                         + " vs B단계 " + "/".join("60↑" if o == "60 넘음" else f"{float(o):.0f}" for o in old))
    lines += ["", "## 2. ⌀60 µm, 깊이 20 / 250 / 480 µm — ①·② 모양 비교 최대 (포화값 기준, 부호 포함)", "",
              "| 깊이 [µm] | ① 모양 [%] (시각) | ② 모양 [%] (시각) | 참고: 20 ms 기준 ① / ② | 2000 s 끝값 비 ① / ② [%] |", "|---|---|---|---|---|"]
    for z in (20.0, 250.0, 480.0):
        r = rows[(60.0, z)]
        fp, ff = r["faces"]["pump"], r["faces"]["far"]
        lines.append(f"| {z:g} | {fp['shape_pct']:+.2f} ({fp['shape_t_ms']:.3g} ms) | {ff['shape_pct']:+.2f} ({ff['shape_t_ms']:.3g} ms) | {fp['shape20_pct']:+.2f} / {ff['shape20_pct']:+.2f} | {fp['end_ratio_pct']:+.2f} / {ff['end_ratio_pct']:+.2f} |")
    lines += ["", "## 3. 20 ms 기준과의 비교 요약", ""]
    # which (metric, method, z) cells changed category
    def cat(v, line=2.0, line1=1.0):
        return "보임" if v >= line else ("경계" if v >= line1 else "안 보임")
    changes = []
    for z in (20.0, 250.0, 480.0):
        r = rows[(60.0, z)]
        for f, no in FACE_NO.items():
            new, old = abs(r["faces"][f]["shape_pct"]), abs(r["faces"][f]["shape20_pct"])
            if cat(new) != cat(old):
                changes.append(f"⌀60 µm, 깊이 {z:g} µm, {no}: {old:.2f} % ({cat(old)}) → {new:.2f} % ({cat(new)})")
    lines += ["- " + c for c in changes] or ["- ⌀60 µm 세 깊이의 ①·② 판정 범주는 바뀌지 않았다."]
    for mk in METRICS:
        for no in ("①", "②"):
            diffs = []
            for z in Z:
                v = lim[(mk, no)][z][0]
                old = prev.get((MLABEL[mk], no), {}).get(f"z{z:g}_um")
                oldv = float("nan") if old in (None, "60 넘음") else float(old)
                if not ((np.isnan(v) and np.isnan(oldv)) or (np.isfinite(v) and np.isfinite(oldv) and abs(v - oldv) < 0.5)):
                    diffs.append(f"{z:g} µm: {('60 넘음' if np.isnan(oldv) else f'{oldv:.0f}')} → {('60 넘음' if np.isnan(v) else f'{v:.0f}')}")
            lines.append(f"- {MLABEL[mk]} {no} 한계: " + ("; ".join(diffs) if diffs else "변화 없음"))
    (C.OUT / "answer_cw_saturation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
