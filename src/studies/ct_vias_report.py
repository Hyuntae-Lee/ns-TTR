"""Summary of the CT-via runs (results/ct_vias): cases.csv, summary figures and the Word report
'TGV CT via 시뮬레이션 결과 보고.docx'.  Vias that are not finished yet are left out.

Run from the src directory:   .venv\\Scripts\\python.exe studies\\ct_vias_report.py [--no-docx]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "studies"))

from ct_vias import CASES_DIR, FIG_DIR, OUT, SUM_DIR, conditions, via_files, via_id  # noqa: E402
from detection_map import CRITERIA_DEFAULT, N_SIGMA  # noqa: E402
from multi_void import WINDOW_US, setup_mpl  # noqa: E402

SIGMA3 = N_SIGMA * CRITERIA_DEFAULT["sigma"]
C_MIN = CRITERIA_DEFAULT["c_min"]
TITLE = "TGV CT via 시뮬레이션 결과 보고"


def load():
    geo = {s["id"]: s for s in json.loads((SUM_DIR / "vias.json").read_text(encoding="utf-8"))}
    rows = {}
    for p in via_files():
        jp = CASES_DIR / f"{via_id(p)}.json"
        if jp.exists():
            r = json.loads(jp.read_text(encoding="utf-8"))
            r["geo"] = geo.get(r["id"], {})
            rows[r["id"]] = r
    return geo, rows


def curves(cid):
    return np.load(CASES_DIR / f"{cid}.npz")


CSV_COLS = ["id", "n_components", "n_voids", "void_volume_um3", "depth_min_um", "R_cu_um", "n_unknowns", "n_theta", "n_steps", "wall_s",
            "dT_base_max_K", "dT_ideal_max_K", "filled_minus_ideal_peak_K", "void_minus_base_K", "t_peak_s", "ratio", "contrast_max",
            "t_contrast_max_s", "via_minus_ideal_peak_K", "scaled_dRR_diff", "noise_margin", "ratio_margin", "detectable", "limiting",
            "energy_error", "mean_iterations"]


def write_csv(rows):
    with open(OUT / "cases.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLS + ["void_fraction_pct", "largest_eq_diam_um", "wall_R_mean_um"], extrasaction="ignore")
        w.writeheader()
        for r in rows.values():
            g = r["geo"]
            w.writerow(dict(r, void_fraction_pct=g.get("void_fraction_pct"), largest_eq_diam_um=g.get("largest_eq_diam_um"),
                            wall_R_mean_um=(g.get("wall_radius_um") or {}).get("mean")))


# ----------------------------------------------------------------------------- figures
def fig_overview(rows, plt):
    ids = list(rows)
    vf = np.array([rows[i]["geo"].get("void_fraction_pct", 0.0) for i in ids])
    big = np.array([rows[i]["geo"].get("largest_eq_diam_um", 0.0) for i in ids])
    dmin = np.array([rows[i]["depth_min_um"] if not math.isnan(rows[i]["depth_min_um"]) else 500.0 for i in ids])
    pk = np.array([abs(rows[i]["void_minus_base_K"]) * 1e3 for i in ids])
    nm = np.array([rows[i]["noise_margin"] for i in ids])
    rm = np.array([rows[i]["ratio_margin"] for i in ids])
    det = np.array([rows[i]["detectable"] for i in ids])
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.2))
    ax = axs[0]
    sc = ax.scatter(vf, np.maximum(pk, 1e-4), c=dmin, cmap="viridis_r", s=40 + 4 * big, edgecolors="k", linewidths=0.5)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_yscale("log")
    ax.set_xlabel("void 부피비 [%]")
    ax.set_ylabel("void 신호 |ΔT| 피크 [mK]")
    ax.set_title("via 별 void 신호 (색 = 가장 얕은 void 깊이, 크기 = 최대 void 지름)")
    fig.colorbar(sc, ax=ax, label="가장 얕은 zoned void 윗면 깊이 [μm]")
    ax.grid(alpha=0.3, which="both")
    ax = axs[1]
    ax.scatter(nm, rm, c=["#d62728" if d else "#1f77b4" for d in det], s=30)
    for i, x, y in zip(ids, nm, rm):
        if x > 0.3 or y > 0.3:
            ax.annotate(i.replace("144619_", "A ").replace("173419_", "B "), (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.axvline(1.0, color="gray", ls=":")
    ax.axhline(1.0, color="gray", ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("잡음 여유 (10 K 스케일 |ΔR/R| / 3σ)")
    ax.set_ylabel("대비 여유 (|대비| / 2 %)")
    ax.set_title("검출 판정: 둘 다 1 을 넘어야 검출 가능 (빨강)")
    ax.grid(alpha=0.3, which="both")
    ax = axs[2]
    base = np.array([rows[i]["dT_base_max_K"] * 1e3 for i in ids])
    ideal = np.array([rows[i]["dT_ideal_max_K"] * 1e3 for i in ids])
    wall = np.array([(rows[i]["geo"].get("wall_radius_um") or {}).get("mean", np.nan) for i in ids])
    ax.scatter(wall, base - ideal, s=25)
    ax.set_xlabel("벽 반지름 평균 [μm]")
    ax.set_ylabel("baseline 피크 차이  실제 via(void 채움) − 이상 원통 [mK]")
    ax.set_title("실제 단면의 효과 (void 와 무관한 baseline 차이)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(SUM_DIR / "fig_overview.png", dpi=120)
    plt.close(fig)


def fig_curves(rows, plt):
    ids = sorted(rows, key=lambda i: -abs(rows[i]["void_minus_base_K"]))[:12]
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
    cm = plt.get_cmap("tab20")
    for k, i in enumerate(ids):
        c = curves(i)
        axs[0].plot(c["times"] * 1e6, c["dT_diff"] * 1e3, color=cm(k % 20), label=i)
        axs[1].plot(c["times"] * 1e6, c["contrast"] * 100, color=cm(k % 20), label=i)
    axs[0].set_xlim(0, WINDOW_US)
    axs[0].set_xlabel("t [μs]")
    axs[0].set_ylabel("void - baseline ΔT [mK]")
    axs[0].set_title("void 신호가 큰 12 개 via (같은 축)")
    axs[0].legend(fontsize=7, ncol=2)
    axs[0].grid(alpha=0.3)
    axs[1].axhline(C_MIN * 100, color="gray", ls=":")
    axs[1].set_xlim(0, WINDOW_US)
    axs[1].set_xlabel("t [μs]")
    axs[1].set_ylabel("상대 대비 [%]")
    axs[1].set_title("상대 대비 ΔT / ΔT_baseline")
    axs[1].legend(fontsize=7, ncol=2)
    axs[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(SUM_DIR / "fig_curves_top12.png", dpi=120)
    plt.close(fig)


def fig_ideal(rows, plt):
    """Via minus ideal cylinder (what a measurement against a nominal reference would see) for all vias."""
    ids = list(rows)
    fig, ax = plt.subplots(figsize=(8, 5))
    for i in ids:
        c = curves(i)
        ax.plot(c["times"] * 1e6, (c["dT_void"] - c["dT_ideal"]) * 1e3, color="#1f77b4", alpha=0.35, lw=0.8)
    ax.set_xlim(0, WINDOW_US)
    ax.set_xlabel("t [μs]")
    ax.set_ylabel("실제 via − 이상 원통 ΔT [mK]")
    ax.set_title(f"{len(ids)} via: 실제 단면 + void 의 합산 효과 (이상 40 μm 원통 기준)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(SUM_DIR / "fig_via_minus_ideal.png", dpi=120)
    plt.close(fig)


T0 = 293.15
C_TR = -1.5e-4


def fig_dTT_dRR_via(rows, cid, plt):
    """Per-via signal figure: dT / T0 (left) and dR / R (right) versus time for the via as it is, its void-filled
    baseline and the ideal cylinder, with the two difference curves on the same axes."""
    c = curves(cid)
    r = rows[cid]
    c_tr = r["conditions"].get("c_tr", C_TR)
    t = c["times"] * 1e6
    sets = [("실제 via (void 포함)", c["dT_void"], "#d62728", "-"), ("void 를 채운 baseline", c["dT_base"], "#1f77b4", "-"),
            ("이상 원통 (R = 40 μm)", c["dT_ideal"], "gray", "--"), ("void 신호 = via − baseline", c["dT_void"] - c["dT_base"], "#2ca02c", ":"),
            ("via − 이상 원통", c["dT_void"] - c["dT_ideal"], "#9467bd", "-.")]
    fig, axs = plt.subplots(2, 2, figsize=(14, 9.5))
    for col_i, (scale, ylabel, title) in enumerate(((1e4 / T0, "ΔT / T₀ [×10⁻⁴]  (T₀ = 293.15 K)", "상대 온도 변화 ΔT / T₀"),
                                                   (c_tr * 1e4, "ΔR / R [×10⁻⁴]", f"열반사 신호 ΔR / R  ((dR/dT)/R = {c_tr:.2e} /K)"))):
        ax = axs[0, col_i]
        for lab, y, col, ls in sets:
            ax.plot(t, y * scale, color=col, ls=ls, label=lab)
        ax.set_title(title + "  — 전체 곡선 (같은 축)")
        ax2 = axs[1, col_i]
        for lab, y, col, ls in sets[3:]:
            ax2.plot(t, y * scale, color=col, ls=ls, label=lab)
        ax2.set_title("차이 곡선만 확대: void 신호와 via − 이상 원통")
        for a in (ax, ax2):
            a.axvspan(0, r["tau_p_s"] * 1e6, color="orange", alpha=0.12)
            a.axhline(0, color="k", lw=0.6)
            a.set_xlim(0, WINDOW_US)
            a.set_xlabel("t [μs]")
            a.set_ylabel(ylabel)
            a.legend(fontsize=8)
            a.grid(alpha=0.3)
    fig.suptitle(f"{cid} — {r['label']}", fontsize=12)
    fig.tight_layout()
    (FIG_DIR / "signals").mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "signals" / f"{cid}_dTT_dRR.png", dpi=120)
    plt.close(fig)


def fig_dTT_dRR_all(rows, plt):
    """All vias on the same axes: the void signal and the via-minus-ideal curve, as dT / T0 and dR / R."""
    ids = list(rows)
    cm = plt.get_cmap("viridis")
    order = sorted(ids, key=lambda i: abs(rows[i]["void_minus_base_K"]))
    fig, axs = plt.subplots(2, 2, figsize=(15, 9.5))
    for row_i, (key, title) in enumerate((("sig", "void 신호 (via − void 채운 baseline)"), ("ideal", "실제 via − 이상 원통"))):
        for col_i, (scale, ylabel) in enumerate(((1e4 / T0, "ΔT / T₀ [×10⁻⁴]"), (C_TR * 1e4, "ΔR / R [×10⁻⁴]"))):
            ax = axs[row_i, col_i]
            for k, i in enumerate(order):
                c = curves(i)
                y = (c["dT_void"] - c["dT_base"]) if key == "sig" else (c["dT_void"] - c["dT_ideal"])
                ax.plot(c["times"] * 1e6, y * scale, color=cm(k / max(1, len(order) - 1)), lw=0.9, alpha=0.85,
                        label=i if (key == "sig" and k >= len(order) - 6) else None)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xlim(0, WINDOW_US)
            ax.set_xlabel("t [μs]")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{title}: {len(ids)} via (색 = 신호 크기 순)")
            ax.grid(alpha=0.3)
            if key == "sig":
                ax.legend(fontsize=7, title="가장 큰 6개")
    fig.tight_layout()
    fig.savefig(SUM_DIR / "fig_all_dTT_dRR.png", dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------- docx
def build_docx(geo, rows):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    FONT = "Malgun Gothic"
    doc = Document()
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.0)
        s.top_margin = s.bottom_margin = Cm(2.0)
    st = doc.styles["Normal"]
    st.font.name, st.font.size = FONT, Pt(10)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    for name in ("Heading 1", "Heading 2", "Heading 3", "Title"):
        hs = doc.styles[name]
        hs.font.name = FONT
        hs.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        hs.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)

    def P(text, bold=False, italic=False, size=None, align=None, style=None):
        p = doc.add_paragraph(style=style)
        r = p.add_run(text)
        r.bold, r.italic = bold, italic
        if size:
            r.font.size = Pt(size)
        if align == "c":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        return p

    def H(text, level):
        return doc.add_heading(text, level)

    def B(text):
        return P(text, style="List Bullet")

    def table(header, data, widths=None, size=8.0):
        t = doc.add_table(rows=1, cols=len(header))
        t.style = "Light Grid Accent 1"
        for i, h in enumerate(header):
            c = t.rows[0].cells[i]
            c.text = ""
            run = c.paragraphs[0].add_run(str(h))
            run.bold = True
            run.font.size = Pt(size)
        for row in data:
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""
                run = cells[i].paragraphs[0].add_run(str(v))
                run.font.size = Pt(size)
        if widths:
            for row in t.rows:
                for i, w in enumerate(widths):
                    row.cells[i].width = Cm(w)
        doc.add_paragraph()

    def fig(path, caption, width_cm=16.5):
        if not path.exists():
            P(f"[그림 없음: {path.name}]", italic=True)
            return
        doc.add_picture(str(path), width=Cm(width_cm))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        P(caption, italic=True, size=9, align="c")

    cond = conditions()
    ids = list(rows)
    det = [i for i in ids if rows[i]["detectable"]]
    ratio_ok = [i for i in ids if rows[i]["ratio_ok"]]
    noise_ok = [i for i in ids if rows[i]["noise_ok"]]
    ranked = sorted(ids, key=lambda i: -abs(rows[i]["void_minus_base_K"]))
    off = np.array([(rows[i]["dT_base_max_K"] - rows[i]["dT_ideal_max_K"]) * 1e3 for i in ids])     # baseline peak difference, as in the figure
    off_t = np.array([rows[i]["filled_minus_ideal_peak_K"] * 1e3 for i in ids])                      # largest time-resolved difference

    doc.add_heading(TITLE, 0)
    P("CT 분할 데이터(voxels_ml_cu_r1, 81 via)를 복셀 그대로 넣은 ns-TTR 3D 시뮬레이션", size=9, align="c")
    P(f"완료 via {len(ids)} / 81 · 생성 {time.strftime('%Y-%m-%d %H:%M')}", size=9, align="c")

    H("요약", 1)
    B(f"실제 via {len(ids)}개를 CT 복셀(구리·유리·void, 1.4 × 1.4 × 0.7 μm)을 그대로 재질로 써서 3D 로 계산했다. 각 via 를 두 번(있는 그대로, void 를 구리로 채운 baseline) 풀어 "
      "void 신호 ΔT(t) 를 얻고, 이상 40 μm 원통과의 차이도 함께 구했다.")
    n_surf = sum(1 for i in ids if not math.isnan(rows[i]["depth_min_um"]) and rows[i]["depth_min_um"] < 10.0)
    B(f"검출 기준(10 K 스케일, 3σ = {SIGMA3:g}, 대비 {C_MIN * 100:g} %)을 만족하는 via 는 {len(det)}개" + (f" ({', '.join(det)})" if det else "") +
      f"이며 모두 pump 면에 닿은(10 μm 안) void 를 가진 경우다(그런 via 는 {n_surf}개). 묻힌 void 만 가진 {len(ids) - n_surf}개는 전부 미달이다. "
      f"대비 기준만 넘는 via {len(ratio_ok)}개, 잡음 기준만 넘는 via {len(noise_ok)}개.")
    if ranked:
        top = rows[ranked[0]]
        B(f"void 신호가 가장 큰 via 는 {ranked[0]} (부피비 {top['geo'].get('void_fraction_pct', 0):.2f} %, 최대 void 등가 지름 "
          f"{top['geo'].get('largest_eq_diam_um', 0):.0f} μm): 피크 {abs(top['void_minus_base_K']) * 1e3:.3g} mK, 대비 {top['ratio'] * 100:.2f} %, 판정 "
          f"{'검출 가능' if top['detectable'] else '불가 (' + top['limiting'] + ')'}.")
    B(f"실제 단면(벽 반지름 33~41 μm 로 잘록한 형태)은 void 와 무관하게 baseline 피크를 이상 원통 대비 {off.min():+.1f}~{off.max():+.1f} mK "
      f"(평균 {off.mean():+.1f} mK, 약 {off.mean() / (np.mean([rows[i]['dT_ideal_max_K'] for i in ids]) * 1e3) * 100:.1f} %) 바꾸고, 시간에 따른 차이 곡선은 펄스 중에 최대 {np.abs(off_t).max():.0f} mK 까지 벌어진다. 측정값을 이상 원통과 비교하면 이 차이가 묻힌 void 의 신호보다 크므로, "
      "void 판정은 같은 via 의 void 없는 상태(또는 void 없는 이웃 via)를 기준으로 해야 한다.")

    H("1. 데이터와 방법", 1)
    H("1.1 CT 데이터", 2)
    table(["항목", "값"], [
        ["파일", "CT 데이터 - voxels_ml_cu_r1/<sample>/<via>.npz, 81 via (144619: 40, 173419: 41)"],
        ["라벨", "0 glass, 1 copper, 2 void (z, y, x) 복셀, 복셀 1.407 (일부 1.477) μm, 슬라이스 0.695 (일부 1.253) μm, 길이 500 μm"],
        ["방향", "pump 면 = CT z = 500 μm 끝 (스택을 뒤집어 마지막 슬라이스를 z = 0 으로)"],
        ["구리 벽", "등가 반지름 33~41 μm, z 를 따라 변함 (허리 잘록). 모델 반지름은 최대 footprint + 1.5 μm (43~45 μm), 그 안쪽은 복셀 라벨대로 구리/유리"],
        ["void", "via 당 0~21개 연결 성분, 부피비 중앙값 0.06 %, 최대 1.6 %. 30 μm³ 이상인 성분 주변에 격자를 촘촘히 둠"],
    ], widths=[2.5, 14.0])
    H("1.2 모델과 조건", 2)
    P("ttr_sim.voxels: 셀 안에 중심이 들어오는 복셀의 다수 라벨을 셀 재질로 쓰고, 복셀보다 작은 셀은 셀 중심의 복셀 라벨을 쓴다. 격자: void 성분 주변 "
      "복셀 2개 간격, 로드 안 최대 Δz 4 μm·Δr 3 μm, 벽 띠 Δr 1 μm, 방위각은 void 각폭 기준(최대 15°). 복셀화한 이상 원통 + 타원체 void 로 검증했을 때 "
      "해석 모델과 baseline 0.2 %, void 신호 −4.4 % 차이(복셀 경계 계단과 작은 조각 손실). 실제 via 의 구리 부피는 복셀의 99.5 %, void 부피는 83~95 % 를 재현한다.")
    table(["항목", "값"], [
        ["펄스·빔", f"사각 τp = {cond['tau_p_us'] or 27.6:g} μs, 에너지 GUI 기본값(표면 피크 ≈ 0.13 K), 펌프 가우시안 w = {cond['pump_w_um']:g} μm, 프로브 {cond['probe_w_um']:g} μm, via 중심 정렬"],
        ["관측창", f"{cond['window_us']:g} μs"],
        ["후면", f"산화막 {cond['ox_nm']:g} nm + 열패드 {cond['pad_um']:g} μm + 히트싱크(실온)" if cond["bottom_enabled"] else "단열"],
        ["계산", "via 당 3D 두 번(있는 그대로 / void 채움) + 이상 원통 2D 한 번. 미지수 19~65만, 격자 구조 전처리 CG"],
        ["판정", f"baseline 피크 {CRITERIA_DEFAULT['dT_allowed']:g} K 스케일, |ΔR/R| ≥ {SIGMA3:g}, 피크 시각 대비 ≥ {C_MIN * 100:g} %"],
        ["조건 출처", cond["source"]],
    ], widths=[2.5, 14.0])

    H("2. 결과", 1)
    fig(SUM_DIR / "fig_overview.png", "그림 1. via 별 void 신호 피크 대 부피비(왼쪽), 검출 여유(가운데), 실제 단면에 의한 baseline 차이(오른쪽).")
    fig(SUM_DIR / "fig_curves_top12.png", "그림 2. void 신호가 큰 12 개 via 의 ΔT(t) 와 상대 대비 (같은 축).", 15.5)
    fig(SUM_DIR / "fig_all_dTT_dRR.png", "그림 3. 모든 via 의 void 신호(위)와 실제 via − 이상 원통(아래)을 ΔT/T₀(왼쪽)와 ΔR/R(오른쪽)로 같은 축에 그린 것.")
    H("2.1 via 별 수치", 2)
    hdr = ["via", "void 수", "부피비 %", "최대 void μm", "얕은 깊이 μm", "ΔT 피크 mK", "t [μs]", "대비 %", "|ΔR/R| 10K", "잡음 여유", "대비 여유", "판정", "via−이상 mK"]
    data = []
    for i in ranked:
        r = rows[i]
        g = r["geo"]
        data.append([i, r["n_components"], f"{g.get('void_fraction_pct', 0):.3f}", f"{g.get('largest_eq_diam_um', 0):.1f}",
                     "—" if math.isnan(r["depth_min_um"]) else f"{r['depth_min_um']:.0f}", f"{r['void_minus_base_K'] * 1e3:.3g}", f"{r['t_peak_s'] * 1e6:.0f}",
                     f"{r['ratio'] * 100:.2f}", f"{r['scaled_dRR_diff']:.1e}", f"×{r['noise_margin']:.2f}", f"×{r['ratio_margin']:.2f}",
                     "가능" if r["detectable"] else f"불가({r['limiting']})", f"{r['via_minus_ideal_peak_K'] * 1e3:+.2f}"])
    table(hdr, data, widths=[2.3, 1.0, 1.3, 1.5, 1.5, 1.6, 1.1, 1.2, 1.6, 1.3, 1.3, 2.0, 1.5], size=7)

    H("3. 해석", 1)
    surf = [i for i in ids if not math.isnan(rows[i]["depth_min_um"]) and rows[i]["depth_min_um"] < 10.0]
    buried = [i for i in ids if i not in surf]
    det_surf = [i for i in det if i in surf]
    big_buried = sorted(buried, key=lambda i: -abs(rows[i]["void_minus_base_K"]))[:3]
    B(f"pump 면에 닿거나 10 μm 안에 있는 void 를 가진 via 가 {len(surf)}개다. 검출 가능 {len(det)}개는 모두 이 그룹이고({', '.join(det_surf)}), "
      "신호가 펄스 중(27 μs)에 바로 나타난다. 표면에 열린 void 는 그 자리의 흡수를 없애거나(음의 신호) 표면 바로 아래 열을 가두어(양의 신호) "
      "내부 void 와는 다른 종류의 신호를 낸다. 측정에서 이 via 들은 표면 상태로 먼저 구별되어야 한다.")
    if big_buried:
        txt = ", ".join(f"{i} ({abs(rows[i]['void_minus_base_K']) * 1e3:.3g} mK, 대비 {rows[i]['ratio'] * 100:.2f} %, 가장 얕은 void {rows[i]['depth_min_um']:.0f} μm)" for i in big_buried)
        B(f"묻힌 void 만 가진 via {len(buried)}개는 모두 검출 기준에 못 미친다. 가장 큰 세 경우는 {txt} 이다. 1차 스터디의 규칙대로 신호는 가장 얕은 큰 void 의 "
          "분극률로 정해지는데, 이 샘플의 void 는 대부분 등가 지름 10 μm 안팎이고 깊이 100 μm 이상이어서 단독 70 μm 10 μm void(0.096 mK)보다 작다. "
          + (" 대비 기준은 넘지만 절대 신호가 잡음 기준에 걸리는 경우: " + ", ".join(f"{i} (최대 void {rows[i]['geo'].get('largest_eq_diam_um', 0):.0f} μm, 대비 {rows[i]['ratio'] * 100:.2f} %, 잡음 여유 ×{rows[i]['noise_margin']:.2f})" for i in buried if rows[i]["ratio_ok"]) + "."
             if any(rows[i]["ratio_ok"] for i in buried) else ""))
    B(f"실제 단면 효과(void 를 채운 via − 이상 원통)는 {off.min():+.1f}~{off.max():+.1f} mK 로 via 마다 다르고 평균 {off.mean():+.1f} mK 다. 이 편차가 묻힌 void 의 신호보다 크므로, "
      "void 를 찾으려면 같은 via 의 기준선(또는 벽 형상이 같은 이웃 via)과의 차이를 써야 하고, 공칭 원통과 비교한 차이는 void 가 아니라 벽 형상을 먼저 반영한다.")
    H("4. 한계", 1)
    B("측정 조건을 조사할 수 없어 1차 스터디의 조건을 썼다. 펄스폭·에너지·빔 크기가 다르면 절대값과 판정이 바뀐다.")
    B("복셀 다수결 재질은 30 μm³ 미만의 void 조각을 대체로 잃는다(총 void 부피의 5~17 %). 이 조각들의 신호 기여는 분극률 비례로 같은 비율 이하다.")
    B("pump 면에 닿은 void 가 있는 via(CT 에서 z = 500 μm 면에 void 가 열린 경우)는 표면 구멍처럼 처리된다(그 셀에는 레이저 흡수가 없음).")
    B("via 아래의 실제 구조(패드·기판)는 모르므로 1차 스터디의 후면(산화막 + 열패드 + 히트싱크)을 그대로 두었다. 1 ms 안에서는 영향이 작다.")
    H("참고", 1)
    B("TGV 다중 void 검출 시뮬레이션 결과 보고 (results/superposition): 중첩 규칙과 분극률.")
    B("ns-TTR void 검출한계 시뮬레이션 결과 보고 (results/detection_map): 검출 기준.")

    doc.add_page_break()
    H("부록 A. via 별 그림", 1)
    P("각 via 마다 두 그림: (1) ΔT/T₀ 와 ΔR/R 신호 곡선 — 실제 via, void 를 채운 baseline, 이상 원통, 두 차이 곡선을 같은 축에; "
      "(2) 온도장 MAP(실제 벽, 등가 타원체 윤곽), 평면도, GUI '신호' 페이지의 두 그래프, 지표 표와 void 정보.")
    for i in ranked:
        H(f"{i} — {rows[i]['label']}", 3)
        if (FIG_DIR / "signals" / f"{i}_dTT_dRR.png").exists():
            fig(FIG_DIR / "signals" / f"{i}_dTT_dRR.png", "", 16.0)
        if (FIG_DIR / f"{i}.png").exists():
            fig(FIG_DIR / f"{i}.png", "", 16.0)
    out = OUT / f"{TITLE}.docx"
    doc.save(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-docx", action="store_true")
    args = ap.parse_args()
    geo, rows = load()
    print(f"{len(rows)} finished vias")
    write_csv(rows)
    plt = setup_mpl()
    fig_overview(rows, plt)
    fig_curves(rows, plt)
    fig_ideal(rows, plt)
    fig_dTT_dRR_all(rows, plt)
    for cid in rows:
        fig_dTT_dRR_via(rows, cid, plt)
    if not args.no_docx:
        print("docx:", build_docx(geo, rows))


if __name__ == "__main__":
    main()
