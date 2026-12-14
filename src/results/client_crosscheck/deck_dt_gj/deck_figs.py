"""Presentation figures for the DT-vs-GJ cross-check deck.  Reads the result caches only
(results/client_crosscheck/{cases,phaseB,phaseC}); never starts a solve.  Lock-in / k_eff /
dT-noise criteria are left out on purpose (DT-only, not part of the comparison).
Run from src:  .venv\\Scripts\\python.exe -X utf8 <this file> <out_dir>
"""
from __future__ import annotations
import sys, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = Path.cwd()
sys.path.insert(0, str(SRC)); sys.path.insert(0, str(SRC / "studies"))
from ttr_sim.analysis import height_ratio, shape_diff  # noqa: E402
import client_crosscheck as A  # noqa: E402
import client_crosscheck_b as B  # noqa: E402
import client_crosscheck_c as C  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
RES = SRC / "results" / "client_crosscheck"

DT, GJ = "#1F6FB2", "#D97A2B"
DEPTH_COL = {20.0: "#1F6FB2", 250.0: "#2A9D8F", 480.0: "#C9A227"}
plt.rcParams.update({
    "font.family": ["Noto Sans KR", "Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False,
    "font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "legend.fontsize": 12.5,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "axes.edgecolor": "#5A6470", "axes.labelcolor": "#2B3440",
    "xtick.color": "#2B3440", "ytick.color": "#2B3440", "figure.facecolor": "#F7F8FA", "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#F7F8FA",
})

# ------------------------------------------------------------------ 1. the four configurations (phase A)
for k, (mode, face) in enumerate(A.CONFIG_NO):
    fig, axes = plt.subplots(1, 3, figsize=(16.6, 5.4))
    for i, z in enumerate(A.DEPTHS_UM):
        d = np.load(RES / "cases" / f"{A.case_id(mode, z, 'base')}.npz")
        t, yv, yb = d["t"], d[f"dT_{face}"], d[f"dT_{face}_base"]
        col = DEPTH_COL[z]
        if i == 0:
            axes[0].plot(t * 1e3, yb, "-", color="#1A1F26", lw=2, label="기준 (void 없음)")
        axes[0].plot(t * 1e3, yv, "--", color=col, lw=2, label=f"void 중심 {z:g} µm")
        hr = height_ratio(t, yv, yb, t_min=A.T_MIN, floor=A.FLOOR)
        axes[1].plot(t * 1e3, hr["ratio"] * 100.0, color=col, lw=2, label=f"{z:g} µm")
        sd = shape_diff(t, yv, yb, t_min=A.T_MIN, scaling="peak" if mode == "pulse" else "lsq")
        axes[2].plot(t * 1e3, sd["diff"] * 100.0, color=col, lw=2, label=f"{z:g} µm")
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlim(1e-2, 20); ax.grid(True, which="both", alpha=0.25); ax.set_xlabel("t [ms]")
        if mode == "pulse":
            ax.axvline(A.TAU_P * 1e3, color="grey", lw=1, ls=":")
    axes[0].set_ylabel("ΔT [K]"); axes[0].set_title("온도 곡선 (DT)"); axes[0].legend()
    axes[1].set_ylabel("void/기준 − 1 [%]"); axes[1].set_title("높이 비교"); axes[1].axhline(0, color="k", lw=0.6); axes[1].legend()
    axes[2].set_ylabel("높이 맞춘 뒤 차이 [% of max]"); axes[2].set_title("모양 비교"); axes[2].axhline(0, color="k", lw=0.6); axes[2].legend()
    for ax in axes[1:]:
        ax.axhline(2, color="#C0392B", lw=1, ls="--"); ax.axhline(-2, color="#C0392B", lw=1, ls="--")
    fig.tight_layout(); fig.savefig(OUT / f"config_{k + 1}_{mode}_{face}.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------------ 2. DT vs GJ scatter of the 12 items
# (config, depth, metric, DT, GJ): the value compared in the report's table 4.1 (GJ's own time / definition)
items = [
    ("①", 20, "h", 14.3, 11), ("①", 250, "h", 1.1, 0.8), ("①", 480, "h", 0.1, 0.1),
    ("②", 20, "h", 0.1, 0.1), ("②", 250, "h", 5.4, 4.0), ("②", 480, "h", 0.1, 0.1),
    ("③", 20, "h", 47.8, 36), ("③", 250, "h", 4.1, 3.0), ("③", 480, "h", 0.1, 0.1),
    ("④", 20, "h", 7.2, 7.0), ("④", 250, "h", 17.0, 14.0), ("④", 480, "h", 7.2, 7.0),
    ("①", 20, "s", 2.9, 1.6), ("①", 250, "s", 0.2, 0.2),
    ("②", 250, "s", 0.5, 0.2),
    ("③", 20, "s", 8.4, 6.5), ("③", 250, "s", 0.2, 0.2),
    ("④", 20, "s", 1.0, 0.8), ("④", 250, "s", 4.2, 3.0), ("④", 480, "s", 1.0, 0.8),
]
fig, ax = plt.subplots(figsize=(8.6, 7.2))
xx = np.array([0.07, 80.0])
ax.fill_between(xx, xx / 2, xx * 2, color="#9AA5B1", alpha=0.18, lw=0, label="2배 이내 (판정 ‘일치’)")
ax.plot(xx, xx, "-", color="#1A1F26", lw=1.2, label="1 : 1")
ax.plot(xx, xx * 1.4, "--", color="#C0392B", lw=1.2, label="DT = 1.4 × GJ")
labels: dict = {}
for cfg, z, m, dt, gj in items:
    mk = "o" if m == "h" else "s"
    col = DT if m == "h" else "#2A9D8F"
    ax.plot(gj, dt, mk, ms=10, color=col, mec="white", mew=1.2)
    if dt >= 0.3:
        labels.setdefault((gj, dt), []).append(f"{cfg} {z}")
for (gj, dt), names in labels.items():
    ax.annotate(" · ".join(names), (gj, dt), textcoords="offset points", xytext=(8, -4), fontsize=11, color="#2B3440")
ax.plot([], [], "o", color=DT, ms=10, label="높이 비교 |%|")
ax.plot([], [], "s", color="#2A9D8F", ms=10, label="모양 비교 |%|")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.07, 80); ax.set_ylim(0.07, 80)
ax.set_xlabel("GJ 값 [%]"); ax.set_ylabel("DT 값 [%]"); ax.set_title("12 항목: 같은 부호·같은 자리수, DT 가 1.3–1.5 배 큼")
ax.grid(alpha=0.25, which="both"); ax.legend(loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "scatter_dt_gj.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------------ 3. size–depth limits map (GJ judgement reproduced by DT)
lim = {}
with open(RES / "phaseB" / "limits.csv", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        lim[r["criterion"]] = r
z = np.array(B.DEPTHS_UM)
def row(key):
    return [float("nan") if lim[key][f"z{int(v)}"] == "none" else float(lim[key][f"z{int(v)}"]) for v in z]
fig, ax = plt.subplots(figsize=(11.5, 6.2))
ax.plot(z, [B.CLIENT_LIMITS["shape2"][int(v)] for v in z], "-o", color=GJ, lw=2.5, ms=8, label="GJ 표: 모양 2 % (③+④, 양면)")
ax.plot(z, [B.CLIENT_LIMITS["shape1"][int(v)] for v in z], "--o", color=GJ, lw=1.6, ms=6, label="GJ 표: 모양 1 %")
ax.plot(z, [B.CLIENT_LIMITS["height2"][int(v)] for v in z], ":o", color=GJ, lw=1.6, ms=6, label="GJ 표: 높이 2 %")
ax.plot(z, row("pulse_shape2_mirror"), "-s", color=DT, lw=2.5, ms=8, label="DT 재현: 모양 2 % (③+④, 양면)")
ax.plot(z, row("pulse_shape1_mirror"), "--s", color=DT, lw=1.6, ms=6, label="DT 재현: 모양 1 %")
ax.plot(z, row("pulse_height2_mirror"), ":s", color=DT, lw=1.6, ms=6, label="DT 재현: 높이 2 %")
ax.plot(z, row("cw_shape2"), "^", color="#7A5CC4", ms=9, label="DT: CW ①+② 모양 2 % (20 µm 만 검출)")
ax.axhspan(60, 66, color="#C0392B", alpha=0.12, lw=0); ax.text(250, 62.5, "60 µm 까지 미검출", ha="center", va="center", fontsize=12, color="#C0392B")
ax.set_xlabel("void 중심 깊이 [µm]"); ax.set_ylabel("최소 검출 지름 [µm]"); ax.set_ylim(0, 66); ax.set_xlim(0, 500)
ax.grid(alpha=0.25); ax.legend(loc="lower center", ncol=2)
ax.set_title("최소 검출 지름 vs 깊이 — GJ 판정(모양·높이 비교)을 DT 코어로 재현")
fig.tight_layout(); fig.savefig(OUT / "limits_map.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------------ 4. d^3 scaling at depth 250 µm (phase B)
rows = {}
with open(RES / "phaseB" / "cases.csv", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        rows[r["id"]] = r
print("phaseB cases columns:", list(next(iter(rows.values())).keys())[:40])

# ------------------------------------------------------------------ 5. saturation (phase C)
fig, axes = plt.subplots(1, 2, figsize=(16.6, 5.6))
for h, col, lw in zip(C.H_VALUES, ("#7FB3D5", DT, "#0E3F6B"), (1.6, 2.6, 1.6)):
    d = np.load(RES / "phaseC" / "cases" / f"h{h:g}_base.npz")
    axes[0].plot(d["t"], d["dT_pump"], color=col, lw=lw, label=f"DT 펌프면 h = {h:g}")
    axes[0].plot(d["t"], d["dT_far"], "--", color=col, lw=lw, label=f"DT 반대면 h = {h:g}")
    y = d["dT_pump"]; axes[1].plot(d["t"], y / y[-1] * 100.0, color=col, lw=lw, label=f"DT 펌프면 h = {h:g}")
axes[0].plot([1.0, 2000.0], [C.CLIENT["dT_1s_K"], C.CLIENT["dT_sat_K"]], "*", color=GJ, ms=18, mec="#1A1F26", label="GJ (h 12): 1 s 11.9 K, 포화 16.3 K")
axes[1].plot([1.0, C.CLIENT["t90_s"], C.CLIENT["t99_s"]], [73, 90, 99], "*", color=GJ, ms=18, mec="#1A1F26", label="GJ (h 12): 73 % @ 1 s, 90 % @ 8 s, 99 % @ 52 s")
for ax in axes:
    ax.set_xscale("log"); ax.set_xlim(1e-5, 2000); ax.grid(alpha=0.25, which="both"); ax.set_xlabel("t [s]"); ax.legend()
axes[0].set_ylabel("ΔT [K]"); axes[0].set_title("CW 10 mW 흡수, 유리판 ⌀100 mm 공기 중 (대류 h [W/m²K])")
axes[1].set_ylabel("끝값 대비 [%]"); axes[1].set_title("포화 진행 (펌프면)")
fig.tight_layout(); fig.savefig(OUT / "saturation.png", dpi=150); plt.close(fig)
print("done:", sorted(p.name for p in OUT.glob("*.png")))
