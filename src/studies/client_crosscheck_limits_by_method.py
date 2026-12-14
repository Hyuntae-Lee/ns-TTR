"""Per-method minimum detectable diameters from the phase-B caches (no solve), plus the checks of the request."""
import sys, json, csv
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
SRC = Path(r"D:\projects\ns-TTR Simulator\git\src")
sys.path.insert(0, str(SRC)); sys.path.insert(0, str(SRC / "studies"))
import numpy as np
import client_crosscheck as A
import client_crosscheck_b as B
from ttr_sim.analysis import shape_diff, height_ratio

rows = {}
for mode in ("cw", "pulse"):
    for z in B.DEPTHS_UM:
        for d in B.DIAMS_UM:
            r = json.loads((B.CASES_DIR / f"{B.case_id(mode, d, z)}.json").read_text(encoding="utf-8")); rows[r["id"]] = r
L = 500.0
Z = B.DEPTHS_UM
METHODS = {"①": ("cw", "pump"), "②": ("cw", "far"), "③앞": ("pulse", "pump"), "④": ("pulse", "far")}
METRICS = {"shape2": ("shape_pct", 2.0), "shape1": ("shape_pct", 1.0), "height2": ("height_floor10_pct", 2.0), "height1": ("height_floor10_pct", 1.0)}


def lim_face(mode, face, key, th, z):
    pts = [dict(d_um=d, v=abs(rows[B.case_id(mode, d, z)]["faces"][face][key])) for d in B.DIAMS_UM]
    return B.min_diameter(pts, "v", th)["d"]


def mirror(z):
    return round(L - z, 6)


out = {}   # (metric, row) -> {z: (d, source)}
for mk, (key, th) in METRICS.items():
    base = {m: {z: lim_face(mo, fc, key, th, z) for z in Z} for m, (mo, fc) in METHODS.items()}
    base["③뒤"] = {z: base["③앞"][mirror(z)] for z in Z}
    for m in ("①", "②", "③앞", "④", "③뒤"):
        out[(mk, m)] = {z: (base[m][z], m) for z in Z}
    for name, members in (("양면(③앞+③뒤+④)", ("③앞", "③뒤", "④")), ("앞면만(③앞+④)", ("③앞", "④"))):
        res = {}
        for z in Z:
            cands = [(base[m][z], m) for m in members if np.isfinite(base[m][z])]
            res[z] = min(cands) if cands else (float("nan"), "–")
        out[(mk, name)] = res

ROWS = ["①", "②", "③앞", "④", "③뒤", "양면(③앞+③뒤+④)", "앞면만(③앞+④)"]
MLABEL = {"shape2": "모양 비교 2 %", "shape1": "모양 비교 1 %", "height2": "높이 비교 2 %", "height1": "높이 비교 1 %"}


def cell(v, src, with_src):
    if not np.isfinite(v):
        return "60 넘음"
    return f"{v:.0f}" + (f" ({src})" if with_src else "")


# CSV
csv_path = B.OUT / "limits_by_method.csv"
with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["metric", "method"] + [f"z{z:g}_um" for z in Z] + [f"z{z:g}_source" for z in Z])
    for mk in METRICS:
        for m in ROWS:
            w.writerow([MLABEL[mk], m] + [("60 넘음" if not np.isfinite(out[(mk, m)][z][0]) else f"{out[(mk, m)][z][0]:.1f}") for z in Z]
                       + [out[(mk, m)][z][1] for z in Z])
print("CSV ->", csv_path)
# markdown
for mk in METRICS:
    print(f"\n**{MLABEL[mk]} — 최소 검출 지름 [µm]**\n")
    print("| 방법 | " + " | ".join(f"{z:g}" for z in Z) + " |")
    print("|---|" + "---|" * len(Z))
    for m in ROWS:
        src = m.startswith("양면") or m.startswith("앞면")
        print(f"| {m} | " + " | ".join(cell(*out[(mk, m)][z], src) for z in Z) + " |")
# check vs limits.csv
lim_csv = {r[0]: r for r in csv.reader(open(B.OUT / "limits.csv", encoding="utf-8-sig"))}
print("\nlimits.csv pulse_shape2_mirror:", lim_csv["pulse_shape2_mirror"][2:])
print("this table 양면 shape2:        ", [f"{out[('shape2', '양면(③앞+③뒤+④)')][z][0]:.1f}" for z in Z])
print("limits.csv pulse_shape1_mirror:", lim_csv["pulse_shape1_mirror"][2:], "| this:", [f"{out[('shape1', '양면(③앞+③뒤+④)')][z][0]:.1f}" for z in Z])
print("limits.csv pulse_height2_mirror:", lim_csv["pulse_height2_mirror"][2:], "| this:", [f"{out[('height2', '양면(③앞+③뒤+④)')][z][0]:.1f}" for z in Z])
print("limits.csv cw_height2 (one side):", lim_csv["cw_height2"][2:])

# 2. disc 60 shape maxima (phase A caches, 3 decimals) and the B caches for comparison
print("\n**⌀60 µm 원판, 모양 비교 최대 [%] (A단계 캐시 results/client_crosscheck/cases/*_base.json, 부호 포함)**\n")
print("| 깊이 | ① | ② | ③ | ④ |  (B단계 캐시 phaseB/cases, CW 껍질 f_min 50 Hz) |")
print("|---|---|---|---|---|---|")
for z in (20.0, 250.0, 480.0):
    a = {m: json.loads((A.CASES_DIR / f"{A.case_id(mo, z, 'base')}.json").read_text(encoding="utf-8"))["faces"][fc]["shape_pct"] for m, (mo, fc) in METHODS.items()}
    b = {m: rows[B.case_id(mo, 60.0, z)]["faces"][fc]["shape_pct"] for m, (mo, fc) in METHODS.items()}
    print(f"| {z:g} | " + " | ".join(f"{a[m]:+.3f}" for m in METHODS) + " | " + ", ".join(f"{b[m]:+.3f}" for m in METHODS) + " |")

# 3. CW height 52 vs 53
print("\n**CW 높이 2 % 한계, 한 면 펌핑 (cw_height2) vs 양면 (mirror)**")
one = {z: out[("height2", "①")][z][0] for z in Z}
two = {z: out[("height2", "②")][z][0] for z in Z}
print("① :", {f"{z:g}": f"{v:.1f}" for z, v in one.items()})
print("② :", {f"{z:g}": f"{v:.1f}" for z, v in two.items()})
comb = {z: np.nanmin([one[z], two[z]]) for z in Z}
print("①+② 한 면:", {f"{z:g}": f"{v:.1f}" for z, v in comb.items()})
print("①+② 양면 :", {f"{z:g}": f"{np.nanmin([comb[z], comb[mirror(z)]]):.1f}" for z in Z})

# 4. CW shape-criterion sensitivity, ① z20 d60: phase A (20 ms) and phase C (2000 s, h 12) curves
print("\n**① 깊이 20 µm, ⌀60: CW 모양 비교의 기준 민감도**")
dA = np.load(A.CASES_DIR / f"{A.case_id('cw', 20.0, 'base')}.npz")
dC = np.load(SRC / "results" / "client_crosscheck" / "phaseC" / "cases" / "h12_z20.npz")
print("| 곡선 (파일) | 맞춤 기준 | 시간창 | 모양 차 최대 [%] (시각) |")
print("|---|---|---|---|")
for label, d, tv, tb in (("A단계 20 ms, 단열 (cases/cw_z20_base.npz)", dA, "dT_pump", "dT_pump_base"), ("C단계 2000 s, h 12 (phaseC/cases/h12_z20.npz)", dC, "dT_pump", "dT_pump_base")):
    t, yv, yb = d["t"], d[tv], d[tb]
    for t_end in (1e-3, 5e-3, 20e-3, 0.1, 1.0, 10.0, 100.0, 2000.0):
        if t_end > t[-1] * 1.001:
            continue
        for t_min in (10e-6, 100e-6, 1e-3):
            if t_min >= t_end:
                continue
            sd = shape_diff(t, yv, yb, t_min=t_min, t_max=t_end, scaling="peak")
            print(f"| {label} | 끝값 @ {t_end:g} s = 1 | t ≥ {t_min * 1e6:g} µs | {sd['value'] * 100:+.2f} ({sd['t_at'] * 1e3:.3g} ms) |")
    sd = shape_diff(t, yv, yb, t_min=10e-6, scaling="lsq")
    print(f"| {label} | 최소자승 배율 | t ≥ 10 µs | {sd['value'] * 100:+.2f} ({sd['t_at'] * 1e3:.3g} ms), 창 안쪽 극값 {A._interior_extremum(t, sd['diff']) * 100:+.2f} |")
hr = height_ratio(dC["t"], dC["dT_pump"], dC["dT_pump_base"], t_min=10e-6, floor=0.1)
print("C단계 끝값 비 (2000 s):", f"{(dC['dT_pump'][-1] / dC['dT_pump_base'][-1] - 1) * 100:+.2f} %", "최대 높이비", f"{hr['value'] * 100:+.2f} % @ {hr['t_at'] * 1e3:.3g} ms")
