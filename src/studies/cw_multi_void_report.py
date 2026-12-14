"""Word report of the CW multi-void study (docs/cw-multi-void-study-plan.md §6).  Reads the caches only
(results/cw_multi_void/cases) and never starts a solve; cases not finished yet are marked "대기".

Outputs: results/cw_multi_void/report/{cw_multi_void_report.docx, figs/*.png}
Run from src:   .venv\\Scripts\\python.exe studies\\cw_multi_void_report.py
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cw_multi_void as mv  # noqa: E402
import cw_void_detect as s1  # noqa: E402
import cw_void_detect_report as R  # noqa: E402  (document helpers: R.doc, R.p, R.table, R.figure, R.bullets)

REP = mv.OUT / "report"
FIG = REP / "figs"
# categorical slots 1-4 (dataviz reference palette, fixed order): one colour per indicator
COL = {"dk": "#2a78d6", "dT_pump": "#eb6834", "dT_far": "#1baf7a", "R_th": "#eda100"}
IND_LABEL = {"dk": "Δk/k (k_eff)", "dT_pump": "펌프면 ΔT 최대", "dT_far": "반대면 ΔT 최대", "R_th": "R_th (양면 차)"}
GREEN = "DDF0DD"

# Findings written after reading the final numbers (edited by hand; the tables below are generated).
FINDINGS: list[str] = [
    "가설대로다. 깊이 방향으로 쌓인 void (종 배열) 는 단독 신호의 합보다 작고, 옆으로 나란한 void (횡 배열) 는 합보다 크다. "
    "Δk/k 의 중첩 비율은 축 위 쌍이 0.82 (표면 간격 2.5 µm) → 0.995 (80 µm), 나란한 쌍이 1.15 (표면 간격 2.5 µm) → 1.04 (25 µm) 이다. "
    "두 경우 모두 간격이 벌어질수록 1 로 돌아가지만, 횡 배열의 상호작용이 더 멀리 미친다 (종 쌍 g 40 µm: 0.98, 횡 쌍 표면 간격 25 µm: 1.04).",
    "개수가 늘면 효과도 커진다. 축 위 적층 (간격 5 µm) 의 비율은 N 2 → 3 → 4 → 6 → 8 에서 0.85 → 0.80 → 0.77 → 0.74 → 0.73 으로 내려간다 "
    "(앞쪽 void 가 뒤쪽 void 를 열 그늘에 가린다). r_off 20 링은 N 2 → 3 → 4 에서 1.05 → 1.16 → 1.36 으로 올라간다. 링 4 개 (단면의 39 %) 에서는 "
    "남은 구리 통로가 좁아져 직렬 저항이 단독 합보다 훨씬 커진다.",
    "지표마다 비율이 1 에서 벗어나는 정도가 다르다. 반대면 ΔT 와 Δk/k 가 가장 크게 벗어나고 (적층 N 8: 0.81 / 0.73, 링 N 4: 1.41 / 1.36), R_th 가 그다음, "
    "펌프면 ΔT 가 가장 작다 (0.93 / 1.16). 펌프면 ΔT 는 펌프에 가장 가까운 void 가 주로 정하기 때문이다. "
    "같은 깊이 배치 (V, H, D, E 적층·링) 에서는 단독 void 들의 ΔT 최대 시각이 같아서 (펌프면 약 5 ms, 반대면 관측창 끝 t*), "
    "단독 최대의 합과 단독 Δ 곡선 합의 최대가 같다 (차이 < 0.2 %). 깊이가 흩어진 무작위 배치는 면 근처 void 의 반대면 ΔT 가 반대 부호로 "
    "약 3 ms 에 최대가 되므로, 반드시 곡선 합으로 비교해야 한다 (E 무작위 반대면: 최대의 합 기준 1.83, 곡선 합 기준 0.98).",
    "대각 배치 (z 235 / 265 쌍을 옆으로 x 만큼 엇갈림) 는 종 배열에서 횡 배열로 연속적으로 바뀐다: Δk/k 비율 0.86 (x 0) → 0.87 → 0.90 → 0.94 → 0.97 → 0.99 (x 25). "
    "축 투영이 겹치지 않게 되는 x 25 µm 에서 거의 정확히 합이 된다. 겹친 단면의 비율이 그늘 효과를 정한다.",
    "같은 총 부피 (⌀44.5 한 개 = 4 × ⌀28.0) 라도 배치에 따라 Δk/k 가 2 배 넘게 다르다: 축 위 적층 −1.36 %, 무작위 −1.52 %, 한 개 −1.75 %, r_off 22 링 −2.81 %. "
    "부피보다 막힌 단면 (적층 12 %, 한 개 31 %, 링 49 %) 이 신호를 정한다. 네 경우 모두 k_eff 로 검출되지만, 펌프면 ΔT 로는 하나도 검출되지 않는다.",
    "검출: ⌀25 하나 (Δk/k −0.31 %) 는 검출되지 않는다. 축 위 4 개 이상 적층, 링 3–4 개, 무작위 8 개 (세 시드 모두) 는 k_eff 기준 (0.89 %) 을 넘는다. "
    "펌프면 ΔT 기준 (20.1 mK) 은 무작위 시드 1·2 (20.1, 20.7 mK — 시드 1 은 기준선에 걸침) 와 펌프면 바로 아래 배치 (F) 만 넘는다.",
    "면 근처 (F) 에서는 Δk/k 부호가 + 다 (단일 void 와 같다). 축 위 쌍의 Δk/k 비율 2.1–2.3 은 단독 Δk/k 가 0 에 가까워서 (z 45: −0.07 %, z 15: +0.16 %) "
    "생긴 값이라 물리적 의미가 약하다. 이 구간에서는 열용량 결손 (+) 과 직렬 저항 (−) 이 상쇄되기 때문이다. 나란한 쌍의 비율은 0.89–0.99 다. "
    "반대면 쪽 거울 배치의 Δk/k 는 펌프면 쪽과 같다 (3-D: 0.249 / 0.247 %, 0.363 / 0.363 %). 축 위 쌍만 0.173 / 0.163 % 로 0.01 % 다른데, "
    "단독 z 15 / 485 (0.156 / 0.146 %) 에서도 같은 차이가 있어 면 바로 앞 격자 차이로 본다. σ_k (0.30 %) 보다 훨씬 작다.",
    "무작위 8 개는 단독 합으로 Δk/k 를 3–7 % 이내, 펌프면·반대면 ΔT 를 3 % 이내로 예측한다 (Δk/k 비율 0.93–0.97, ΔT 비율 0.97–1.03). 깊이가 흩어져 있어 "
    "그늘 (−) 과 통로 (+) 효과가 서로 상쇄된다. 단독 void 라이브러리로 실제 배열을 미리 평가할 수 있다는 뜻이다. 단, void 들이 같은 깊이에 몰려 있으면 "
    "위의 횡 배열 보정 (+5–40 %) 이 필요하다.",
    "ns-TTR 반사형 결과 (메모리 multi-void-study: 종 쌍 간격 5 µm 0.92, 횡 쌍 간격 2 µm 1.05) 와 같은 방향이다. CW 의 Δk/k 에서는 효과가 더 크고 "
    "(종 쌍 g 5: 0.86, 횡 쌍 g 2.5: 1.15), 펌프면 ΔT 에서는 비슷하다 (0.96 / 1.06). ns-TTR 신호는 펌프면 근처의 열용량에 민감하고, CW 의 k_eff 는 "
    "via 전체를 지나는 직렬 열저항을 보기 때문으로 해석한다 (내 해석).",
]


# ----------------------------------------------------------------------------- data
CASES, SKIPPED, ALIASES = mv.build_cases()
RUNS = mv.load_runs()
T = mv.thresholds()
SP = {cid: mv.superposition(r, RUNS) for cid, r in RUNS.items()}
MULTI = [cid for cid, c in CASES.items() if c["series"] != "S"]


def run(cid):
    return RUNS.get(ALIASES.get(cid, cid))


def ratio(cid, ind):
    sp = SP.get(ALIASES.get(cid, cid))
    if not sp:
        return None
    return sp[ind]["ratio_curve" if ind.startswith("dT") else "ratio"]


def fr(x, fmt=".3f"):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, fmt)


def det(r):
    j = mv.judge(r, T)
    return ("k" if j["k"] else "") + ("·p" if j["p"] and j["k"] else ("p" if j["p"] else "")) or "—"


# ----------------------------------------------------------------------------- figures
def fig_gap(plt):
    """Ratio vs surface gap: V pair (g) and H pair (s − 25) on one axis, one colour per indicator."""
    from matplotlib.ticker import NullFormatter
    gv = [2.5, 5, 10, 20, 40, 80]
    sh = [27.5, 30, 35, 40, 45, 50]
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    for ax, inds in zip(axs, (("dk", "R_th"), ("dT_pump", "dT_far"))):
        for ind in inds:
            ax.plot(gv, [ratio(f"V_pair_g{g:g}", ind) for g in gv], "o-", color=COL[ind], lw=2, ms=7, label=f"{IND_LABEL[ind]} — 종 쌍")
            ax.plot([s - 25 for s in sh], [ratio(f"H_pair_s{s:g}", ind) for s in sh], "s--", color=COL[ind], lw=2, ms=7,
                    mfc="white", label=f"{IND_LABEL[ind]} — 횡 쌍")
        ax.axhline(1.0, color="#888", lw=1)
        ax.set_xscale("log")
        ax.set_xticks([2.5, 5, 10, 20, 40, 80])
        ax.set_xticklabels(["2.5", "5", "10", "20", "40", "80"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("void 표면 간격 [µm]")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axs[0].set_ylabel("중첩 비율 = 계산값 / 단독 합")
    fig.tight_layout()
    return save(fig, "ratio_vs_gap.png")


def fig_n(plt):
    """Ratio and |Δk/k| vs number of voids: stack on the axis (pitch 30) vs ring r_off 20."""
    ns, nr = [2, 3, 4, 6, 8], [2, 3, 4]
    sid = lambda n: "V_pair_g5" if n == 2 else f"V_stack_N{n}"  # noqa: E731
    rid = lambda n: "H_pair_s40" if n == 2 else f"H_ring_N{n}"  # noqa: E731
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axs[0]
    for ind in ("dk", "dT_far", "dT_pump"):
        ax.plot(ns, [ratio(sid(n), ind) for n in ns], "o-", color=COL[ind], lw=2, ms=7, label=f"{IND_LABEL[ind]} — 축 위 적층")
        ax.plot(nr, [ratio(rid(n), ind) for n in nr], "s--", color=COL[ind], lw=2, ms=7, mfc="white", label=f"{IND_LABEL[ind]} — r_off 20 링")
    ax.axhline(1.0, color="#888", lw=1)
    ax.set_xlabel("void 개수 N (⌀25 µm)")
    ax.set_ylabel("중첩 비율 = 계산값 / 단독 합")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5)
    ax = axs[1]
    s1v = abs(RUNS["S_d25.0_r0.0_z250.0"]["dk_pct"])
    ax.plot([1] + ns, [s1v] + [abs(run(sid(n))["dk_pct"]) for n in ns], "o-", color=COL["dk"], lw=2, ms=7, label="축 위 적층 (계산)")
    ax.plot([1] + nr, [abs(RUNS["S_d25.0_r20.0_z250.0"]["dk_pct"])] + [abs(run(rid(n))["dk_pct"]) for n in nr], "s--", color=COL["dk"],
            lw=2, ms=7, mfc="white", label="r_off 20 링 (계산)")
    ax.plot([1] + ns, [s1v] + [abs(SP[ALIASES.get(sid(n), sid(n))]["dk"]["sum"]) for n in ns], ":", color="#555", lw=1.5, label="축 위 적층 (단독 합)")
    ax.axhline(T["k"], color="#c03030", lw=1.2, ls="-.", label=f"검출 기준 3σ_k = {T['k']:.2f} %")
    ax.set_xlabel("void 개수 N (⌀25 µm)")
    ax.set_ylabel("|Δk/k| [%]")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return save(fig, "ratio_vs_n.png")


def fig_diag(plt):
    xs = [0, 5, 10, 15, 20, 25]
    did = lambda x: "V_pair_g5" if x == 0 else f"D_x{x}"  # noqa: E731
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for ind in ("dk", "dT_far", "R_th", "dT_pump"):
        ax.plot(xs, [ratio(did(x), ind) for x in xs], "o-", color=COL[ind], lw=2, ms=7, label=IND_LABEL[ind])
    ax.axhline(1.0, color="#888", lw=1)
    ax.set_xlabel("횡 이동 x [µm] (z 235 void 는 +x/2, z 265 void 는 −x/2)")
    ax.set_ylabel("중첩 비율 = 계산값 / 단독 합")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return save(fig, "ratio_vs_diag.png")


def fig_equal_volume(plt):
    ids = ["E_stack4", "E_random4_s1", "E_single_d44.5", "E_ring4"]
    lab = ["4 × ⌀28\n축 위 적층", "4 × ⌀28\n무작위", "⌀44.5\n한 개", "4 × ⌀28\nr_off 22 링"]
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.4))
    x = np.arange(len(ids))
    for ax, ind, unit in ((axs[0], "dk", "|Δk/k| [%]"), (axs[1], "dT_far", "|반대면 ΔT 최대| [mK]")):
        val = [abs(RUNS[i]["dk_pct"]) if ind == "dk" else abs(RUNS[i]["time"]["far"]["max_abs_mK"]) for i in ids]
        ax.bar(x, val, width=0.55, color=COL[ind], label="계산")
        sums = [abs(SP[i][ind]["sum_curve" if ind.startswith("dT") else "sum"]) if SP.get(i) else None for i in ids]
        ax.plot([xi for xi, s in zip(x, sums) if s], [s for s in sums if s], "D", color="#333", ms=8,
                label="단독 합" + (" (Δ 곡선 합의 최대)" if ind.startswith("dT") else ""))
        if ind == "dk":
            ax.axhline(T["k"], color="#c03030", lw=1.2, ls="-.", label=f"검출 기준 {T['k']:.2f} %")
        ax.set_xticks(x)
        ax.set_xticklabels(lab, fontsize=9)
        ax.set_ylabel(unit)
        ax.grid(alpha=0.25, axis="y")
        ax.legend(fontsize=8)
    fig.tight_layout()
    return save(fig, "equal_volume.png")


def fig_library(plt):
    zs = list(range(25, 476, 25))
    rr = [RUNS[f"S_d25.0_r0.0_z{z:.1f}"] for z in zs]
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.2))
    axs[0].plot(zs, [r["dk_pct"] for r in rr], "o-", color=COL["dk"], lw=2, ms=6)
    axs[0].axhline(0, color="#888", lw=1)
    axs[0].set_ylabel("Δk/k [%]")
    for f in ("pump", "far"):
        axs[1].plot(zs, [r["time"][f]["max_abs_mK"] for r in rr], "o-", color=COL[f"dT_{f}"], lw=2, ms=6, label=IND_LABEL[f"dT_{f}"])
    axs[1].axhline(0, color="#888", lw=1)
    axs[1].set_yscale("symlog", linthresh=1.0)
    axs[1].set_ylabel("ΔT 변화 최대 [mK] (|값| < 1 선형)")
    axs[1].legend(fontsize=8)
    for ax in axs:
        ax.set_xlabel("void 중심 깊이 z [µm] (펌프면 = 0)")
        ax.set_xticks(range(0, 501, 50))
        ax.grid(alpha=0.25)
    fig.tight_layout()
    return save(fig, "single_library.png")


def fig_curves(plt, ids, name):
    """Δ curves (pump / far) of the multi case and the sum of its singles' Δ curves, same time axis."""
    fig, axs = plt.subplots(1, len(ids), figsize=(4.3 * len(ids), 3.9), squeeze=False)
    for ax, cid in zip(axs[0], ids):
        cid = ALIASES.get(cid, cid)
        m = mv._delta_curves(cid)
        t = m["t"] * 1e3
        for f in ("pump", "far"):
            acc = np.zeros_like(m["t"])
            for s in CASES[cid]["singles"]:
                d = mv._delta_curves(s)
                acc += np.interp(m["t"], d["t"], d[f])
            ax.plot(t, m[f] * 1e3, "-", color=COL[f"dT_{f}"], lw=2, label=f"{'펌프면' if f == 'pump' else '반대면'} 계산")
            ax.plot(t, acc * 1e3, "--", color=COL[f"dT_{f}"], lw=1.5, label=f"{'펌프면' if f == 'pump' else '반대면'} 단독 합")
        ax.axhline(0, color="#888", lw=1)
        ax.set_xscale("log")
        ax.set_xlim(t[1], t[-1])
        ax.set_title(cid, fontsize=10)
        ax.set_xlabel("t [ms]")
        ax.grid(alpha=0.25)
    axs[0][0].set_ylabel("ΔT 변화 [mK]")
    axs[0][0].legend(fontsize=7.5)
    fig.tight_layout()
    return save(fig, name)


def fig_parity(plt):
    """Computed vs Σ singles for every multi-void case: Δk/k and far-face ΔT."""
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.0))
    marks = {"V": "o", "H": "s", "D": "^", "E": "D", "F": "v", "R": "*"}
    for ax, ind, unit in ((axs[0], "dk", "Δk/k [%]"), (axs[1], "dT_far", "반대면 ΔT 최대 [mK]")):
        lo = hi = 0.0
        for ser, mk in marks.items():
            pts = [(SP[c][ind]["sum_curve" if ind.startswith("dT") else "sum"], SP[c][ind]["multi"]) for c in MULTI
                   if c in RUNS and SP.get(c) and CASES[c]["series"] == ser]
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, mk, color=COL[ind], ms=9 if mk == "*" else 7, mfc="white" if ser in "HE" else COL[ind],
                        label=f"{ser} {mv.SERIES[ser]}")
                lo, hi = min(lo, *xs, *ys), max(hi, *xs, *ys)
        pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "-", color="#888", lw=1, label="계산 = 단독 합")
        ax.set_xlabel(f"단독 합 {unit}")
        ax.set_ylabel(f"계산 {unit}")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return save(fig, "parity.png")


def save(fig, name):
    import matplotlib.pyplot as plt
    fig.savefig(FIG / name, dpi=130)
    plt.close(fig)
    return FIG / name


# ----------------------------------------------------------------------------- tables
def series_table(ids):
    rows, fills = [], []
    for cid in ids:
        r = run(cid)
        c = CASES.get(ALIASES.get(cid, cid))
        if r is None:
            rows.append([cid, c["label"] if c else "", "", "", "대기"] + [""] * 9)
            fills.append(None)
            continue
        sp = SP.get(r["id"]) or {}
        g = lambda k, q: sp.get(k, {}).get(q)  # noqa: E731
        j = mv.judge(r, T)
        rows.append([cid + (f" (= {ALIASES[cid]})" if cid in ALIASES else ""), c["label"], c["n_voids"], f"{c['blocked_frac'] * 100:.0f}",
                     f"{r['dk_pct']:+.3f}", fr(g("dk", "sum"), "+.3f"), fr(g("dk", "ratio")),
                     f"{r['time']['pump']['max_abs_mK']:+.2f}", fr(g("dT_pump", "ratio_curve")),
                     f"{r['time']['far']['max_abs_mK']:+.2f}", fr(g("dT_far", "ratio_curve")), fr(g("R_th", "ratio")), r["solver"],
                     f"{r['wall_total_s'] / 60:.1f}"])
        fills.append([None] * 4 + [GREEN if j["k"] else None] + [None] * 2 + [GREEN if j["p"] else None] + [None] * 6)
    R.table(["id", "배치", "N", "막힌 단면 %", "Δk/k [%]", "단독 합", "비율", "펌프 ΔT [mK]", "비율", "반대 ΔT [mK]", "비율",
             "R_th 비율", "솔버", "분"], rows, font_size=6.5, align_right_from=2, fills=fills,
            widths_cm=[2.5, 3.6, 0.6, 1.0, 1.1, 1.1, 0.9, 1.1, 0.9, 1.1, 0.9, 0.9, 0.8, 0.6])


def summary_table():
    reps = [("V", "V_pair_g2.5"), ("V", "V_pair_g20"), ("V", "V_stack_N8"), ("H", "H_pair_s27.5"), ("H", "H_pair_s40"), ("H", "H_ring_N4"),
            ("D", "D_x15"), ("E", "E_stack4"), ("E", "E_ring4"), ("E", "E_random4_s1"), ("F", "F_pump_pair_s30"), ("R", "R_N8_s1"),
            ("R", "R_N8_s2"), ("R", "R_N8_s3")]
    rows, fills = [], []
    for ser, cid in reps:
        r = run(cid)
        if r is None:
            continue
        j = mv.judge(r, T)
        rows.append([f"{ser} {mv.SERIES[ser]}", CASES[cid]["label"], fr(ratio(cid, "dk"), ".2f"), fr(ratio(cid, "dT_pump"), ".2f"),
                     fr(ratio(cid, "dT_far"), ".2f"), fr(ratio(cid, "R_th"), ".2f"), f"{r['dk_pct']:+.2f}", f"{r['time']['pump']['max_abs_mK']:+.1f}",
                     "검출" if j["k"] else "—", "검출" if j["p"] else "—"])
        rr = [ratio(cid, k) for k in ("dk", "dT_pump", "dT_far", "R_th")]
        fills.append([None, None] + [("FBE3D6" if v and v > 1.03 else ("D6E6FB" if v and v < 0.97 else None)) for v in rr]
                     + [None, None, GREEN if j["k"] else None, GREEN if j["p"] else None])
    R.table(["계열", "대표 배치", "Δk/k 비율", "펌프 ΔT 비율", "반대 ΔT 비율", "R_th 비율", "Δk/k [%]", "펌프 ΔT [mK]", "k_eff 판정", "펌프면 판정"],
            rows, font_size=7.5, align_right_from=2, fills=fills,
            widths_cm=[1.9, 4.1, 1.35, 1.35, 1.35, 1.35, 1.35, 1.35, 1.45, 1.45])


def case_list_table():
    rows = []
    for cid in MULTI:
        c = CASES[cid]
        vs = "; ".join(f"⌀{v['d']:g} r{v['r_off']:g} θ{math.degrees(v['theta']):.0f}° z{v['z']:g}" for v in c["voids"])
        rows.append([cid, c["n_voids"], f"{c['volume_um3'] / 1e3:.1f}", f"{c['blocked_frac'] * 100:.1f}", vs])
    R.table(["id", "N", "부피 [10³ µm³]", "막힌 단면 %", "void (지름, r_off, θ, 중심 깊이 z) [µm]"], rows, font_size=6.5, align_right_from=1,
            widths_cm=[2.6, 0.8, 1.6, 1.5, 10.5])


def singles_table():
    rows = []
    for cid, c in CASES.items():
        if c["series"] != "S" or cid not in RUNS:
            continue
        r = RUNS[cid]
        v = c["voids"][0]
        rows.append([cid, f"{v['d']:g}", f"{v['r_off']:g}", f"{v['z']:g}", f"{r['dk_pct']:+.4f}", f"{r['time']['pump']['max_abs_mK']:+.3f}",
                     f"{r['time']['far']['max_abs_mK']:+.3f}", f"{r['indicators']['two_face']['rel_pct']:+.3f}", r["solver"], f"{r['wall_total_s'] / 60:.1f}"])
    R.table(["id", "⌀", "r_off", "z", "Δk/k [%]", "펌프 ΔT [mK]", "반대 ΔT [mK]", "R_th [%]", "솔버", "분"], rows, font_size=6.5, align_right_from=1)


# ----------------------------------------------------------------------------- report
def build():
    REP.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    plt = R.setup_mpl()
    f_gap, f_n, f_diag, f_eq = fig_gap(plt), fig_n(plt), fig_diag(plt), fig_equal_volume(plt)
    f_lib, f_par = fig_library(plt), fig_parity(plt)
    f_cur = fig_curves(plt, ["V_stack_N8", "H_ring_N4", "R_N8_s2"], "curves.png")
    pending = [c for c in CASES if c not in RUNS]
    n3 = [r for r in RUNS.values() if r["solver"] == "3-D"]
    doc, p = R.doc, R.p

    doc.add_paragraph("CW 투과 측정 — 다중 void 배치에 따른 신호 특성", style="Title")
    p(f"작성 {time.strftime('%Y-%m-%d')} · ns-TTR Simulator (CW 모드) · 계획서 docs/cw-multi-void-study-plan.md · "
      f"스크립트 studies/cw_multi_void.py (계산), cw_multi_void_report.py (이 보고서) · 결과 results/cw_multi_void/",
      size=9, color=(0x55, 0x55, 0x55))
    if pending:
        p(f"초안: 끝나지 않은 케이스 {len(pending)} 개 (표에 '대기').", bold=True, color=(0xC0, 0x30, 0x30))

    # 1. summary
    doc.add_heading("1. 요약", level=1)
    p(f"구리 via (지름 80 µm, 길이 500 µm, 유리 기판) 안에 혼자서는 검출되지 않는 공기 void (구 ⌀25 µm) 를 여러 개 두고, 배치에 따라 "
      f"투과 신호가 각 void 단독 신호의 합과 어떻게 다른지 계산했다. 다중 배치 {len(MULTI)} 개와, 그 비교에 필요한 단독 void {len(CASES) - len(MULTI)} 개를 "
      f"모두 계산했다 (3-D {len(n3)} 회). 중첩 비율 = 다중 계산값 / 각 void 단독 계산값의 합. 1 보다 작으면 서로 가리고, 크면 서로 키운다.")
    summary_table()
    p("파란 칸 = 비율 < 0.97 (합보다 작음), 주황 칸 = 비율 > 1.03 (합보다 큼), 초록 칸 = 검출 (k_eff |Δk/k| ≥ "
      f"{T['k']:.2f} %, 펌프면 ΔT 변화 ≥ {T['p']:.1f} mK). ΔT 비율은 단독 Δ 곡선을 같은 시간축에서 더한 곡선의 최대와 비교했다.", size=8.5)
    doc.add_heading("핵심 결과", level=2)
    R.bullets(FINDINGS)

    # 2. series
    doc.add_heading("2. 단독 void 라이브러리 (S)", level=1)
    p("축 위 ⌀25 µm void 를 z 25–475 µm 에 25 µm 간격으로 두었다 (2-D). Δk/k 는 z ↔ L − z 대칭이고, 면 근처 (z 25, 475) 에서 부호가 + 로 바뀐다. "
      "펌프면 ΔT 는 펌프면에 가까울수록 커진다 (z 25: 21.6 mK, 혼자서 기준을 겨우 넘음). 반대면 ΔT 도 면 근처에서 부호가 바뀐다. 다중 케이스가 요구하는 "
      "축 밖 단독 void 는 3-D 반원통으로 계산했다 (부록 A.4).")
    R.figure(f_lib, "그림 1. 단독 ⌀25 µm void (축 위) 의 신호 vs 중심 깊이. 왼쪽 Δk/k, 오른쪽 펌프면·반대면 ΔT 변화 최대 (세로축 symlog).")

    doc.add_heading("3. 종 배열 (V) 과 횡 배열 (H)", level=1)
    p("V: 축 위 쌍, 쌍 중심 z 250 µm, 표면 간격 g. 적층은 피치 30 µm (간격 5 µm) 로 N 개를 z 250 µm 중심에 쌓았다 (2-D). "
      "H: z 250 µm 에 r_off ±s/2 로 나란한 쌍 (θ 0 / π), 표면 간격 = s − 25 µm. 링은 r_off 20 µm 에 등간격 (3-D 전체 원). "
      "r_off 20 링 6 개는 이웃 void 가 겹쳐 (표면 간격 −5 µm) 기하 규칙에 맞지 않으므로 계산하지 않았다.")
    series_table([c for c in MULTI if c.startswith("V_")] + ["V_stack_N2"])
    series_table([c for c in MULTI if c.startswith("H_")] + ["H_ring_N2"])
    R.figure(f_gap, "그림 2. 중첩 비율 vs 표면 간격. 실선·채운 원 = 축 위 쌍 (V), 점선·빈 사각 = 나란한 쌍 (H). 색 = 지표.")
    R.figure(f_n, "그림 3. void 개수의 영향. 왼쪽: 중첩 비율 (실선 = 축 위 적층, 점선 = r_off 20 링; N 2 는 V_pair_g5 / H_pair_s40). "
                  "오른쪽: |Δk/k| 와 검출 기준. N 1 = 단독 void.")
    R.figure(f_cur, "그림 4. ΔT 변화 곡선, 계산 (실선) 과 단독 Δ 곡선의 합 (점선). 축 위 적층 8 개 / 링 4 개 / 무작위 8 개 (시드 2).")

    doc.add_heading("4. 대각 배치 (D)", level=1)
    p("z 235 µm void 를 (x/2, θ 0), z 265 µm void 를 (x/2, θ π) 에 두었다. 쌍의 중심은 축 위에 있고, 위아래 void 는 옆으로 x 만큼 엇갈린다. "
      "x 0 은 V_pair_g5 (표면 간격 5 µm) 이고, x 25 µm 에서 축 투영이 서로 겹치지 않는다.")
    series_table(["D_x0"] + [c for c in MULTI if c.startswith("D_")])
    R.figure(f_diag, "그림 5. 중첩 비율 vs 횡 이동 x (종 → 횡 전환).")

    doc.add_heading("5. 같은 총 부피 (E)", level=1)
    p("구 ⌀44.5 µm 한 개 (1단계의 기준 void, 스텝 FFT 경로로 다시 계산) 와 같은 부피 4 × ⌀28.0 µm 를 축 위 적층 (간격 5 µm), r_off 22 µm 링, 무작위 "
      "(시드 1: 깊이 50–450 µm, r_off + 14 ≤ 38 µm) 로 두었다. 무작위 배치의 중첩 비율은 ⌀28 단독 void 들의 합 기준이다.")
    series_table([c for c in MULTI if c.startswith("E_")])
    R.figure(f_eq, "그림 6. 같은 총 부피, 배치별 |Δk/k| (왼쪽) 과 |반대면 ΔT| (오른쪽). 막대 = 계산, ◆ = ⌀28 단독 합 (ΔT 는 Δ 곡선 합의 최대).")

    doc.add_heading("6. 면 근처 (F)", level=1)
    p("펌프면 쪽: 축 위 쌍 (중심 z 15 / 45 µm, 간격 5 µm), 나란한 쌍 z 25 µm (s 30, 40 µm). 반대면 쪽: 같은 배치를 z ↔ L − z 로 옮겼다. "
      "면 근처에서는 단독 Δk/k 가 0 에 가까워 Δk/k 비율이 불안정하다 (핵심 결과 7).")
    series_table([c for c in MULTI if c.startswith("F_")])

    doc.add_heading("7. 무작위 (R) 와 단독 합 예측", level=1)
    p("⌀25 µm 8 개, 중심 깊이 50–450 µm, r_off + 12.5 ≤ 38 µm, 표면 간격 ≥ 2.5 µm, 시드 1·2·3 (순차 기각 추출). 그림 7 은 모든 다중 케이스의 "
      "계산값과 단독 합을 비교한다. 대각선에서 아래·위로 벗어난 것이 각각 종·횡 배열이다 (Δk/k 는 음수이므로, 대각선보다 0 에 가까우면 합보다 작음).")
    series_table([c for c in MULTI if c.startswith("R_")])
    R.figure(f_par, "그림 7. 계산값 vs 단독 합, 모든 다중 케이스. 왼쪽 Δk/k, 오른쪽 반대면 ΔT 최대. 기호 = 계열, 선 = 계산 = 단독 합.")

    # 8. ns-TTR comparison
    doc.add_heading("8. ns-TTR 반사형 다중 void 결과와의 비교", level=1)
    rows = [["종 쌍 (표면 간격 5 µm)", "0.92", fr(ratio("V_pair_g5", "dT_pump"), ".2f"), fr(ratio("V_pair_g5", "dk"), ".2f"), fr(ratio("V_pair_g5", "dT_far"), ".2f")],
            ["횡 쌍 (표면 간격 2 / 2.5 µm)", "1.05", fr(ratio("H_pair_s27.5", "dT_pump"), ".2f"), fr(ratio("H_pair_s27.5", "dk"), ".2f"),
             fr(ratio("H_pair_s27.5", "dT_far"), ".2f")]]
    R.table(["배치", "ns-TTR (반사)", "CW 펌프면 ΔT", "CW Δk/k", "CW 반대면 ΔT"], rows, font_size=8.5, align_right_from=1)
    p("ns-TTR 값: 2026-10-08 중첩 후속 연구 (studies/superposition.py, 보고서 'TGV 다중 void 검출 시뮬레이션 결과 보고.docx') 의 쌍 비율. void 크기와 깊이가 "
      "이 연구와 다르므로 (ns-TTR: 반폭 10 µm, 깊이 70 µm 부근) 경향만 비교한다. 두 측정 모두 종 배열은 합보다 작고 횡 배열은 크다. 같은 펌프면 쪽 지표 "
      "(ns-TTR 반사 신호, CW 펌프면 ΔT) 끼리는 크기도 비슷하다. via 전체의 직렬 저항을 보는 CW k_eff 와 반대면 ΔT 에서는 배치 효과가 2–3 배 크다.", size=9.5)

    # appendix
    doc.add_heading("부록", level=1)
    doc.add_heading("A.1 고정 조건", level=2)
    R.bullets([
        "단일 void 스터디와 같다 (studies/cw_void_detect.py 상수): CW 10 mW, 반사율 0.6, 플랫 스팟 5.48 µm, 프로브 8 µm 양면, L 500 µm, R_cu 40 µm + 유리 껍질, "
        "f_min 50 Hz, 관측창 20 ms (= t*), Δz 2.5 µm, lock-in 50 Hz–2 kHz 9 점, void k = 0.026 W/m·K (공기), 모든 void 는 구.",
        "lock-in 은 2-D·3-D 모두 스텝 응답 FFT 경로. 기준 via = solver.baseline_config (같은 r–z 격자, 2-D).",
        "3-D: void 가 하나라도 축 밖이면 3-D. 다중 void 는 전체 원 (0–2π), 단독 축 밖 void 는 반원통. fit_resolution 이 격자를 줄인 케이스는 없다 "
        "(모든 케이스 void_cells = 8, 미지수 ≤ 63 만 < 한도 240 만).",
    ])
    doc.add_heading("A.2 판정 기준과 중첩 비율", level=2)
    R.bullets([
        f"k_eff: |Δk/k| ≥ 3σ_k = {T['k']:.2f} % (σ_k {T['k'] / 3:.3f} %, 위상 잡음 0.5°, 스텝 FFT 경로). 펌프면 ΔT 변화 최대 ≥ 3σ_T = {T['p']:.1f} mK.",
        "단독 값: 다중 케이스의 각 void 를 (지름, r_off, z) 로 0.1 µm 반올림한 단독 케이스 (방위각은 결과와 무관). 링 구성원은 하나만 계산.",
        "중첩 비율 = 계산값 / Σ 단독값 (Δk/k, R_th = 양면 차 지표의 변화). ΔT 는 단독 Δ 곡선을 다중 케이스 시간축에 보간해 더한 곡선의 최대와 비교 "
        "(같은 깊이 배치에서는 단독 최대의 합과 0.2 % 이내로 같고, 무작위 배치의 반대면 ΔT 에서만 크게 다르다 — runs.csv 의 dT_*_sum / dT_*_sum_curve).",
        "막힌 단면 = void 축 투영 원들의 합집합 / π R_cu² (격자 801 × 801).",
    ])
    doc.add_heading("A.3 기하 규칙과 케이스 목록", level=2)
    p(f"모든 void 는 r_off + r_half ≤ {mv.WALL_UM:g} µm, 양면에서 {mv.FACE_UM:g} µm 이상 안쪽, 서로 표면 간격 ≥ {mv.GAP_MIN_UM:g} µm. "
      "위반 케이스: " + "; ".join(f"{cid} ({lab})" for cid, lab, _ in SKIPPED) + ". 같은 기하 (한 번만 계산): "
      + ", ".join(f"{a} = {b}" for a, b in ALIASES.items()) + ".", size=9)
    case_list_table()
    doc.add_heading("A.4 단독 void 결과", level=2)
    singles_table()
    doc.add_heading("A.5 계산 시간", level=2)
    w3 = [r["wall_total_s"] / 60 for r in n3]
    w3m = [r["wall_total_s"] / 60 for r in n3 if r["series"] != "S"]
    p(f"3-D {len(n3)} 회, 합 {sum(w3) / 60:.1f} h (다중 {len(w3m)} 회 {sum(w3m) / 60:.1f} h, 최장 {max(w3m):.1f} 분). 2 workers 로 동시 실행 "
      f"(2026-10-28 10:12–13:09). 2-D 는 케이스당 1–2 초. 시간은 기준 via 계산을 포함한 값이며, 두 계산이 동시에 돌 때 약 1.3 배 느려진다.", size=9.5)

    out = REP / "cw_multi_void_report.docx"
    doc.save(out)
    print(f"{out}  ({len(RUNS)} runs, {len(pending)} pending)")


if __name__ == "__main__":
    build()
