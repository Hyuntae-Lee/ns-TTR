"""Word report of the dual-side pulsed CT-via study (docs/ct-vias-dual-side-pulse-plan.md §7).

Figures go to results/ct_vias_dual_pulse/figs, the report to results/ct_vias_dual_pulse.
Run from the src directory:
    .venv\\Scripts\\python.exe studies\\ct_vias_dual_pulse_report.py --figs      # one figure per via (4 processes)
    .venv\\Scripts\\python.exe studies\\ct_vias_dual_pulse_report.py --summary   # analysis tables and summary figures
    .venv\\Scripts\\python.exe studies\\ct_vias_dual_pulse_report.py --docx      # the Word file
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "studies"))

from ct_vias_dual_pulse import CASES_DIR, CONFIGS, N_SIGMA, OUT, PROBE_W, PUMP_W, TAUS, load_side, via_files, via_id  # noqa: E402
from multi_void import setup_mpl as _setup_mpl  # noqa: E402



def setup_mpl():
    plt = _setup_mpl()
    plt.rcParams["axes.unicode_minus"] = False       # the Korean font has no U+2212
    return plt


FIG_DIR, VIA_DIR, PILLAR_DIR, LONG_DIR = OUT / "figs", OUT / "figs" / "vias", OUT / "figs" / "pillars", OUT / "figs" / "via_long"
TITLE = "TGV CT via 양면 펄스 시뮬레이션 결과 보고"
CFG_SHORT = {"a": "a 상단 펌프·상단 프로브", "b": "b 상단 펌프·하단 프로브", "c": "c 하단 펌프·하단 프로브", "d": "d 하단 펌프·상단 프로브"}
TAU_TXT = ["17.2 ns", "69.0 ns", "431 ns", "1.72 µs", "6.90 µs", "27.6 µs", "172 µs", "690 µs", "2.76 ms"]
SIDE = {"a": "top", "b": "top", "c": "bottom", "d": "bottom"}
EPS_R = 5e-5                     # |r| below this prints as 0.00 % and is never highlighted
# Pulse widths shown in the report (2026-11-16, user decision): 17.2 ns, 431 ns, 6.90 µs, 172 µs, 690 µs.
# All 9 stay in cases.csv; the 9-width figures are kept in figs/9widths.
KEEP_K = [0, 2, 4, 6, 7]

# keyword rules (plan §7 d): thresholds shown in the report as a table
KW = dict(trace_frac=0.01, big_um=10.0, centre_ratio=0.5, surf_um=2.0, near_um=15.0, conc=0.6, spread_z=0.6, many=10, spread_n=5, tall=1.5, tall_um=5.0)


# ----------------------------------------------------------------------------- data
def load_all():
    v = pd.read_csv(OUT / "verdict.csv").set_index("id")
    c = pd.read_csv(OUT / "cases.csv")
    s = pd.read_csv(OUT / "void_stats.csv").set_index("id")
    vc = pd.read_csv(OUT / "void_components.csv")
    return v, c, s, vc


def keywords(cid: str, s, vc) -> list[str]:
    g = s.loc[cid]
    cs = vc[vc.id == cid]
    L = g.length_um
    if len(cs) == 0:
        return ["void 없음"]
    out = []
    if g.void_fraction_pct < KW["trace_frac"]:
        out.append("미량 void")
    big = cs.iloc[0]
    if big.eq_diameter_um >= KW["big_um"]:
        where = "가운데" if big.r_center_um <= KW["centre_ratio"] * g.wall_R_mean_um else "가장자리"
        out.append(f"{where} 큰 void")
    small = cs[cs.eq_diameter_um < KW["big_um"]]
    if len(small) >= KW["spread_n"] and small.z_center_um.max() - small.z_center_um.min() >= KW["spread_z"] * L:
        out.append("작은 void 전체 분포")
    elif big.eq_diameter_um < KW["big_um"] and len(cs) < KW["spread_n"] and g.void_fraction_pct >= KW["trace_frac"]:
        out.append("작은 void 소수")
    for name, edge, near in (("상단", cs.z_top_um <= KW["surf_um"], cs.z_top_um <= KW["near_um"]),
                             ("하단", cs.z_bottom_um >= L - KW["surf_um"], cs.z_bottom_um >= L - KW["near_um"])):
        if edge.any():
            d = cs[edge].eq_diameter_um.max()
            out.append(f"{name} 표면 {'큰' if d >= KW['big_um'] else '작은'} void")
        elif near.any():
            out.append(f"{name} 표면 아래 void")
    for name, f in (("상부 집중", g.void_frac_upper), ("중부 집중", g.void_frac_middle), ("하부 집중", g.void_frac_lower)):
        if f >= KW["conc"]:
            out.append(name)
    if cs.touches_wall.any():
        out.append("벽면 부착")
    tall = cs[(cs.eq_diameter_um >= KW["tall_um"]) & (cs.z_extent_um >= KW["tall"] * 2.0 * cs.r_half_um)]
    if len(tall):
        out.append("세로로 긴 void")
    if len(cs) >= KW["many"]:
        out.append("다수 클러스터")
    return out


def spot_overlap() -> pd.DataFrame:
    """Share of the Gaussian pump / probe spot (centred on the via) that falls on non-copper voxels of each face (my calculation)."""
    path = OUT / "spot_overlap.csv"
    if path.exists():
        return pd.read_csv(path).set_index("id")
    rows = []
    for p in via_files():
        r = dict(id=via_id(p))
        for side in ("top", "bottom"):
            vx = load_side(p, side)
            lab = vx.labels[0]
            dz, dy, dx = vx.spacing
            y, x = np.mgrid[0:lab.shape[0], 0:lab.shape[1]]
            r2 = ((y - vx.centre[0]) * dy) ** 2 + ((x - vx.centre[1]) * dx) ** 2
            for w, name in ((PUMP_W, "pump"), (PROBE_W, "probe")):
                g = np.exp(-2.0 * r2 / w ** 2)
                r[f"{side}_{name}_void"] = float((g * (lab != 1)).sum() / g.sum())
        rows.append(r)
    d = pd.DataFrame(rows).set_index("id")
    d.to_csv(path, encoding="utf-8-sig")
    return d


def extra_analysis(c):
    """r per absorbed energy (lost pump absorption on an open void taken out) and the baseline spread at fixed energy (my calculation)."""
    sp = spot_overlap()
    d = c.copy()
    d["loss"] = [sp.loc[i, f"{SIDE[k]}_pump_void"] for i, k in zip(d.id, d.config)]
    d["r_norm"] = (1.0 + d.r) / (1.0 - d.loss) - 1.0
    d["delta_norm"] = d.P_base * d.r_norm
    d["P_fixed"] = d.P_base / d.energy_scale
    sf = d.groupby(["config", "k"]).P_fixed.agg(lambda x: x.std(ddof=1) / x.mean())
    sigma, cmin = 1e-6, 0.03
    d["det_norm"] = (d.delta_norm.abs() >= N_SIGMA * sigma) & (d.r_norm.abs() >= cmin)
    d["det_fixed"] = (d.delta.abs() >= N_SIGMA * sigma) & (d.r.abs() >= cmin)
    return sp, d, sf


# ----------------------------------------------------------------------------- one via
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def fmt_r(r):
    return "0.00" if abs(r) < EPS_R else f"{100 * r:+.2f}"


def draw_section(ax, xy, proj, metal, z, wall, title, plt):
    ext = [xy[0], xy[-1], z[-1], z[0]]
    ax.imshow(np.where(metal, 0.86, 1.0), extent=ext, aspect="auto", cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    m = np.ma.masked_less_equal(proj, 0.0)
    ax.imshow(m, extent=ext, aspect="auto", cmap="inferno_r", vmin=0, vmax=max(20.0, float(proj.max())), interpolation="nearest")
    ax.plot(wall, z, color="#666", lw=0.4)
    ax.plot(-wall, z, color="#666", lw=0.4)
    ax.set_xlim(-48, 48)
    ax.set_ylim(z[-1], z[0])
    ax.set_title(title, fontsize=5.5, pad=2)
    ax.tick_params(labelsize=4.5, length=1.5, width=0.3, pad=1)
    for sp in ax.spines.values():
        sp.set_linewidth(0.3)


def via_figure(cid: str):
    plt = setup_mpl()
    from matplotlib.gridspec import GridSpec
    from matplotlib.ticker import MaxNLocator
    res = json.loads((CASES_DIR / f"{cid}.json").read_text(encoding="utf-8"))
    cv, g = np.load(CASES_DIR / f"{cid}.npz"), np.load(CASES_DIR / f"{cid}_geom.npz")
    rr = np.array([[res["taus"][k]["configs"][c]["r"] for k in range(9)] for c in CONFIGS])
    common = pd.read_csv(OUT / "common_energy.csv").set_index(["k", "side"])["scale"]      # curves on file are per-via 10 K
    fig = plt.figure(figsize=(10.5, 4.85), dpi=170)
    gs = GridSpec(4, 12, figure=fig, width_ratios=[0.62, 0.62, 0.30] + [1.0] * 9, left=0.03, right=0.995, top=0.945, bottom=0.05, wspace=0.34, hspace=0.26)
    z, wall = g["z_um"], g["wall_R_um"]
    a1, a2 = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[:, 1])
    draw_section(a1, g["x_um"], g["void_proj_xz_um"], g["metal_xz"], z, wall, "XZ 단면 투영", plt)
    draw_section(a2, g["y_um"], g["void_proj_yz_um"], g["metal_yz"], z, wall, "YZ 단면 투영", plt)
    a1.set_ylabel("깊이 [µm] (위 = 상단)", fontsize=5.5, labelpad=1)
    a2.set_yticklabels([])
    for a in (a1, a2):
        a.set_xlabel("[µm]", fontsize=5, labelpad=0.5)
    i_all = np.unravel_index(int(np.argmax(np.abs(rr))), rr.shape)
    for i, c in enumerate(CONFIGS):
        side = SIDE[c]
        best = int(np.argmax(np.abs(rr[i])))
        for k in range(9):
            ax = fig.add_subplot(gs[i, k + 3])
            t = cv[f"k{k}_{side}_t"]
            fac = common[(k, side)] / res["taus"][k]["sides"][side]["scale"]
            yt, yb = fac * cv[f"k{k}_{c}_target"], fac * cv[f"k{k}_{c}_base"]
            m = (t > 0) & (t <= 1e-2)
            e = int(np.floor(np.log10(max(np.abs(yb).max(), np.abs(yt).max()))))
            sc = 10.0 ** e
            ax.plot(t[m], yb[m] / sc, color="#777", ls=(0, (2, 1.2)), lw=0.8, zorder=2)
            ax.plot(t[m], yt[m] / sc, color="#c8102e", lw=0.65, zorder=3)
            ax.axvline(TAUS[k], color="#2a6fb0", lw=0.3, alpha=0.6)
            ax.set_xscale("log")
            ax.set_xlim(1e-9, 1e-2)
            ax.set_xticks([1e-8, 1e-6, 1e-4])
            ax.minorticks_off()
            ax.set_xticklabels(["10 ns", "1 µs", "100 µs"] if i == 3 else [])
            ax.tick_params(labelsize=4.3, length=1.3, width=0.3, pad=1)
            ax.grid(alpha=0.2, lw=0.25)
            ax.yaxis.set_major_locator(MaxNLocator(3))
            ax.text(0.03, 0.05, "×10" + str(e).translate(SUP), transform=ax.transAxes, fontsize=4.2, color="#555")
            top = abs(rr[i, k]) >= EPS_R and k == best
            star = (i, k) == tuple(i_all) and abs(rr[i, k]) >= EPS_R
            mark = "#c8102e" if star else "#2a6fb0"
            ax.text(0.97, 0.05, ("★ " if star else "") + fmt_r(rr[i, k]) + " %", transform=ax.transAxes, ha="right", fontsize=6.2 if top else 5.2,
                    fontweight="bold" if top else "normal", color=mark if top else "#222",
                    bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.75))
            for sp in ax.spines.values():
                sp.set_linewidth(1.9 if star else 1.1 if top else 0.3)
                sp.set_color(mark if top else "#333")
            if i == 0:
                ax.set_title(f"τ {TAU_TXT[k]}", fontsize=5.8, pad=2)
        bb = gs[i, 2].get_position(fig)
        fig.text(bb.x0 + 0.6 * bb.width, 0.5 * (bb.y0 + bb.y1), CFG_SHORT[c].replace("·", "\n"), rotation=90, ha="center", va="center", fontsize=5.6)
    VIA_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(VIA_DIR / f"{cid}.png")
    plt.close(fig)
    return cid


# ----------------------------------------------------------------------------- summary figures
def fig_heatmaps(c, v):
    plt = setup_mpl()
    from matplotlib.colors import SymLogNorm
    ids = list(v.sort_values("max_abs_r", ascending=False).index)
    fig, axs = plt.subplots(1, 4, figsize=(11, 13.5), sharey=True)
    for ax, cf in zip(axs, CONFIGS):
        m = c[c.config == cf].pivot(index="id", columns="k", values="r").loc[ids] * 100
        d = c[c.config == cf].pivot(index="id", columns="k", values="detect_default").loc[ids]
        im = ax.imshow(m.values, aspect="auto", cmap="RdBu_r", norm=SymLogNorm(linthresh=0.1, vmin=-100, vmax=100, base=10))
        yy, xx = np.nonzero(d.values)
        ax.scatter(xx, yy, marker="o", s=7, fc="none", ec="k", lw=0.5)
        ax.set_xticks(range(9))
        ax.set_xticklabels(TAU_TXT, rotation=90, fontsize=7)
        ax.set_title(CFG_SHORT[cf], fontsize=9)
    axs[0].set_yticks(range(len(ids)))
    axs[0].set_yticklabels(ids, fontsize=6)
    fig.colorbar(im, ax=axs, shrink=0.45, label="r [%] (대칭 로그 눈금)", pad=0.01)
    fig.savefig(FIG_DIR / "heatmap_r.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def fig_gallery(v, s, kw):
    plt = setup_mpl()
    for sample in ("144619", "173419"):
        ids = [i for i in s.index if i.startswith(sample)]
        n = len(ids)
        ncol = (n + 1) // 2
        fig, axs = plt.subplots(2, ncol, figsize=(10.6, 5.75))
        axs = axs.ravel()
        for ax in axs[n:]:
            ax.axis("off")
        for ax, cid in zip(axs, ids):
            g = np.load(CASES_DIR / f"{cid}_geom.npz")
            draw_section(ax, g["x_um"], g["void_proj_xz_um"], g["metal_xz"], g["z_um"], g["wall_R_um"], "", plt)
            det = bool(v.loc[cid, "detect_default"])
            ax.set_title(cid.split("_")[1], fontsize=7, color="#c8102e" if det else "#222", fontweight="bold" if det else "normal", pad=2)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect(1.0)
        fig.subplots_adjust(left=0.005, right=0.995, top=0.965, bottom=0.005, wspace=0.05, hspace=0.07)
        fig.savefig(FIG_DIR / f"gallery_{sample}.png", dpi=190)
        plt.close(fig)


def via_long_figure(cid: str):
    """The report's graphs of one via (4 configurations x KEEP_K widths) stacked in a single column, one graph per line."""
    plt = setup_mpl()
    from matplotlib.ticker import MaxNLocator
    res = json.loads((CASES_DIR / f"{cid}.json").read_text(encoding="utf-8"))
    cv = np.load(CASES_DIR / f"{cid}.npz")
    nk = len(KEEP_K)
    rr = np.array([[res["taus"][k]["configs"][c]["r"] for k in KEEP_K] for c in CONFIGS])
    common = pd.read_csv(OUT / "common_energy.csv").set_index(["k", "side"])["scale"]
    i_all = tuple(np.unravel_index(int(np.argmax(np.abs(rr))), rr.shape))
    n = 4 * nk
    # same height per graph and the same gaps as the 36-graph version (46 in for 36 rows)
    fig, axs = plt.subplots(n, 1, figsize=(7.2, 46.0 * n / 36))
    pad = 0.008 * 36 / n
    fig.subplots_adjust(left=0.11, right=0.96, top=1 - pad, bottom=pad, hspace=0.62)
    for i, c in enumerate(CONFIGS):
        side = SIDE[c]
        best = int(np.argmax(np.abs(rr[i])))
        for j, k in enumerate(KEEP_K):
            ax = axs[nk * i + j]
            fac = common[(k, side)] / res["taus"][k]["sides"][side]["scale"]
            t = cv[f"k{k}_{side}_t"]
            yt, yb = fac * cv[f"k{k}_{c}_target"], fac * cv[f"k{k}_{c}_base"]
            m = (t > 0) & (t <= 1e-2)
            e = int(np.floor(np.log10(max(np.abs(yb).max(), np.abs(yt).max()))))
            sc = 10.0 ** e
            ax.plot(t[m], yb[m] / sc, color="#666", ls=(0, (3, 1.6)), lw=1.3, zorder=2, label="baseline")
            ax.plot(t[m], yt[m] / sc, color="#c8102e", lw=1.0, zorder=3, label="target")
            ax.axvline(TAUS[k], color="#2a6fb0", lw=0.6, alpha=0.7)
            ax.set_xscale("log")
            ax.set_xlim(1e-9, 1e-2)
            ax.set_xticks([1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2])
            ax.minorticks_off()
            ax.set_xticklabels(["1 ns", "10 ns", "100 ns", "1 µs", "10 µs", "100 µs", "1 ms", "10 ms"])
            ax.tick_params(labelsize=8, length=2.5, width=0.5, pad=1.5)
            ax.grid(alpha=0.25, lw=0.4)
            ax.yaxis.set_major_locator(MaxNLocator(3))
            ax.set_ylabel("ΔR/R ×10" + str(e).translate(SUP), fontsize=8, labelpad=2)
            top = abs(rr[i, j]) >= EPS_R and j == best
            star = (i, j) == i_all and abs(rr[i, j]) >= EPS_R
            mark = "#c8102e" if star else "#2a6fb0"
            ax.set_title(f"{CFG_SHORT[c]}, τ {TAU_TXT[k]}", fontsize=9.5, loc="left", pad=3)
            ax.set_title(("★ " if star else "") + "r = " + fmt_r(rr[i, j]) + " %", fontsize=10 if top else 9.5, loc="right", pad=3,
                         fontweight="bold" if top else "normal", color=mark if top else "#222")
            for sp in ax.spines.values():
                sp.set_linewidth(1.8 if star else 1.2 if top else 0.5)
                sp.set_color(mark if top else "#333")
            if i == 0 and j == 0:
                ax.legend(fontsize=8, loc="lower left", ncol=2, frameon=False)
    LONG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(LONG_DIR / f"{cid}.png", dpi=110)
    plt.close(fig)
    return cid


def pillar_figure(cid: str):
    """Large side view of one via (XZ and YZ void projections, true scale) for the per-via appendix table."""
    plt = setup_mpl()
    g = np.load(CASES_DIR / f"{cid}_geom.npz")
    fig, axs = plt.subplots(1, 2, figsize=(3.0, 5.9), sharey=True)
    for ax, xy, proj, metal, title in ((axs[0], g["x_um"], g["void_proj_xz_um"], g["metal_xz"], "XZ"), (axs[1], g["y_um"], g["void_proj_yz_um"], g["metal_yz"], "YZ")):
        draw_section(ax, xy, proj, metal, g["z_um"], g["wall_R_um"], "", plt)
        ax.set_aspect(1.0)
        ax.set_title(title, fontsize=11, pad=3)
        ax.set_xticks([-40, 0, 40])
        ax.tick_params(labelsize=9.5, length=3, width=0.6, pad=2)
        ax.set_xlabel("[µm]", fontsize=9.5, labelpad=1)
        for sp in ax.spines.values():
            sp.set_linewidth(0.6)
    axs[0].set_yticks(range(0, 501, 100))
    axs[0].set_ylabel("깊이 [µm] (위 = 상단)", fontsize=10, labelpad=2)
    fig.subplots_adjust(left=0.24, right=0.985, top=0.955, bottom=0.075, wspace=0.08)
    PILLAR_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PILLAR_DIR / f"{cid}.png", dpi=170)
    plt.close(fig)
    return cid


def fig_mechanism(v, d):
    """Three separate large figures for the detected-case section of the report."""
    plt = setup_mpl()
    plt.rcParams.update({"font.size": 12})
    d = d[d.k.isin(KEEP_K)]
    a = d.assign(abs_r=d.r.abs()).sort_values("abs_r", ascending=False).drop_duplicates("id").set_index("id")
    v = v.assign(max_abs_r=a.abs_r.reindex(v.index), max_r_config=a.config.reindex(v.index))
    k_last = KEEP_K[-1]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for cf, col, mk, lab in (("d", "#c8102e", "o", "d (하단 펌프)"), ("b", "#2a6fb0", "^", "b (상단 펌프)")):
        x = d[(d.config == cf) & (d.k == k_last)]
        ax.scatter(100 * x.loss, 100 * x.r, s=38, c=col, marker=mk, label=lab)
    ax.plot([0, 75], [0, -75], color="#777", lw=1.0, ls=":", label="r = -(가림 비율)")
    ax.set_xlabel("펌프 스팟이 void 에 가려진 비율 [%] (내 계산)", fontsize=13)
    ax.set_ylabel(f"투과 구성 r [%], τ {TAU_TXT[k_last]}", fontsize=13)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=12)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "mechanism_a.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    top = [i for i in v.sort_values("max_abs_r", ascending=False).index[:9]]
    cols = {"a": "#c8102e", "b": "#e0912f", "c": "#2a6fb0", "d": "#3c8d40"}
    for cid, ls in zip(top, ["-", "--", ":", "-.", "-", "--", ":", "-.", "-"]):
        cf = v.loc[cid, "max_r_config"]
        q = d[(d.id == cid) & (d.config == cf)].sort_values("k")
        ax.plot([TAUS[k] for k in q.k], 100 * q.r.abs(), ls=ls, color=cols[cf], marker="o", ms=5, lw=1.6, label=f"{cid} ({cf})")
    ax.axhline(3, color="k", lw=1.0, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-2, 200)
    ax.set_xticks([1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
    ax.set_xticklabels(["10 ns", "100 ns", "1 µs", "10 µs", "100 µs", "1 ms"])
    ax.set_yticks([0.01, 0.1, 1, 10, 100])
    ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    ax.set_xlabel("펄스폭 τ", fontsize=13)
    ax.set_ylabel("|r| [%]", fontsize=13)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=10, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "mechanism_b.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    h = d[d.detect_default].groupby(["config", "k"]).size().unstack(fill_value=0).reindex(index=list(CONFIGS), columns=KEEP_K, fill_value=0)
    ax.imshow(h.values, cmap="Reds", aspect="auto", vmin=0, vmax=max(1, h.values.max()) * 1.6)
    for i in range(4):
        for j in range(len(KEEP_K)):
            ax.text(j, i, h.values[i, j], ha="center", va="center", fontsize=14)
    ax.set_xticks(range(len(KEEP_K)))
    ax.set_xticklabels([TAU_TXT[k] for k in KEEP_K], rotation=0, fontsize=12)
    ax.set_yticks(range(4))
    ax.set_yticklabels(list(CONFIGS), fontsize=13)
    ax.set_xlabel("펄스폭 τ", fontsize=13)
    ax.set_ylabel("구성", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "mechanism_c.png", dpi=170)
    plt.close(fig)


def summary():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    v, c, s, vc = load_all()
    kw = {i: keywords(i, s, vc) for i in s.index}
    sp, d, sf = extra_analysis(c)
    fig_mechanism(v, d)
    if "--all-figs" in sys.argv:   # 9-width heatmap and the galleries are not used by the 5-width report
        fig_heatmaps(c, v)
        fig_gallery(v, s, kw)
    pd.DataFrame({"id": list(kw), "keywords": [", ".join(x) for x in kw.values()]}).to_csv(OUT / "keywords.csv", index=False, encoding="utf-8-sig")
    print("detected default", int(v.detect_default.sum()))
    print("det_norm vias", sorted(d[d.det_norm].id.unique()))
    print("det_fixed vias", sorted(d[d.det_fixed].id.unique()))
    cnt = pd.Series([x for k in kw.values() for x in k]).value_counts()
    print(cnt.to_string())
    print(d[d.det_norm].assign(p=lambda x: (100 * x.r_norm).round(1)).groupby("id")[["config", "k", "p"]].apply(lambda x: " ".join(f"{a}{b}:{c}" for a, b, c in zip(x.config, x.k, x.p))).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", action="store_true")
    ap.add_argument("--pillars", action="store_true")
    ap.add_argument("--long", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--docx", action="store_true")
    args = ap.parse_args()
    if args.figs:
        ids = args.only.split(",") if args.only else [p.stem for p in sorted(CASES_DIR.glob("*.json"))]
        with Pool(4) as pool:
            for n, cid in enumerate(pool.imap_unordered(via_figure, ids), 1):
                if n % 10 == 0:
                    print(n, flush=True)
    if args.pillars:
        ids = args.only.split(",") if args.only else [p.stem for p in sorted(CASES_DIR.glob("*.json"))]
        with Pool(4) as pool:
            for _ in pool.imap_unordered(pillar_figure, ids):
                pass
    if args.long:
        ids = args.only.split(",") if args.only else [p.stem for p in sorted(CASES_DIR.glob("*.json"))]
        with Pool(4) as pool:
            for _ in pool.imap_unordered(via_long_figure, ids):
                pass
    if args.summary:
        summary()
    if args.docx:
        from ct_vias_dual_pulse_docx import build
        print(build())


if __name__ == "__main__":
    main()
