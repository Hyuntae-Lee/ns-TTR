"""Word report of the CT vias in the CW transmission mode (reads results/ct_vias_cw only; never solves).

Outputs: results/ct_vias_cw/report/{ct_vias_cw_report.docx, figs/*.png}
Run from src:   .venv\\Scripts\\python.exe studies\\ct_vias_cw_report.py
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
import time
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cw_void_detect as s1  # noqa: E402

SRC = Path(__file__).resolve().parents[1]
OUT = SRC / "results" / "ct_vias_cw"
REP = OUT / "report"
FIG = REP / "figs"
PULSE_CSV = SRC / "results" / "ct_vias" / "cases.csv"
FONT = "Malgun Gothic"

# Findings written after reading the final numbers (edited by hand; the tables are generated).
FINDINGS: list[str] = []

ROWS = sorted((json.loads(p.read_text(encoding="utf-8")) for p in (OUT / "cases").glob("*.json")), key=lambda r: r["id"])
REF = s1.reference_via()
SIGMA_K = REF["sigma_k_pct"]["step_fft"]
TK, TP = s1.N_SIGMA * SIGMA_K, s1.N_SIGMA * s1.SIGMA_T_MK
IDEAL = next((json.loads(p.read_text(encoding="utf-8")) for p in OUT.glob("ideal_L*.json")), None)
N_TOTAL = len(list((SRC.parent / "CT 데이터 - voxels_ml_cu_r1").glob("*/*.npz")))


def pulse_rows() -> dict:
    if not PULSE_CSV.exists():
        return {}
    with open(PULSE_CSV, encoding="utf-8-sig") as fh:
        return {r["id"]: r for r in csv.DictReader(fh)}


PULSE = pulse_rows()


def det(r):
    return r["detect"]["k"], r["detect"]["p"]


# ----------------------------------------------------------------------------- figures
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["DejaVu Sans", "Malgun Gothic"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def fig_signals(plt) -> str:
    """|Δk/k| vs void volume and pump-face ΔT change vs shallowest void depth, with the thresholds."""
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    groups = [("펌프면에 닿은 void 있음", lambda r: r["touches_pump_face"], "C3", "s"),
              ("반대면에 닿은 void 있음", lambda r: (not r["touches_pump_face"]) and r.get("touches_far_face"), "C1", "^"),
              ("묻힌 void 만", lambda r: not r["touches_pump_face"] and not r.get("touches_far_face"), "C0", "o")]
    for lab, sel, col, mk in groups:
        rr = [r for r in ROWS if sel(r) and r["void_volume_um3"] > 0]
        if not rr:
            continue
        axs[0].loglog([r["void_volume_um3"] for r in rr], [max(abs(r["dk_pct"]), 1e-4) for r in rr], mk, color=col, label=lab, ms=5)
        axs[1].semilogy([r["shallowest_um"] for r in rr], [max(abs(r["time"]["pump"]["max_abs_mK"]), 1e-3) for r in rr], mk, color=col, label=lab, ms=5)
    axs[0].axhline(TK, color="k", ls=":")
    axs[0].set_xlabel("via 의 void 총 부피 [µm³]")
    axs[0].set_ylabel("|Δk/k| [%]")
    axs[0].set_title(f"k_eff (반대면·양면 프로브), 판정선 {TK:.2f} %")
    axs[1].axhline(TP, color="k", ls=":")
    axs[1].set_xlabel("가장 얕은 void 의 윗면 깊이 [µm] (펌프면 = 0)")
    axs[1].set_ylabel("|펌프면 ΔT 변화| 최대 [mK]")
    axs[1].set_title(f"펌프면 ΔT (펌프면 프로브), 판정선 {TP:.1f} mK")
    for ax in axs:
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "signals.png", dpi=130)
    plt.close(fig)
    return "signals.png"


def fig_taper(plt) -> str | None:
    """k_eff of the filled real via relative to the ideal 40 um cylinder, vs the mean wall radius."""
    if IDEAL is None:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    x = [r["wall_radius_um"]["mean"] for r in ROWS]
    y = [r["k_eff"]["filled_vs_ideal_pct"] for r in ROWS]
    ax.plot(x, y, "o", ms=5)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("실제 via 의 평균 구리 반경 √(A/π) [µm]")
    ax.set_ylabel("k_eff (void 를 채운 실제 via) / 이상 원통 − 1 [%]")
    ax.set_title("실제 via 모양이 k_eff 절대값에 주는 영향 (이상 원통 R 40 µm 대비)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "taper.png", dpi=130)
    plt.close(fig)
    return "taper.png"


def fig_vs_pulse(plt) -> str | None:
    """CW signals against the pulse-mode (ns-TTR) signal of the same via."""
    pts = [(abs(float(PULSE[r["id"]]["void_minus_base_K"])) * 1e3, abs(r["dk_pct"]), abs(r["time"]["pump"]["max_abs_mK"]))
           for r in ROWS if r["id"] in PULSE]
    if not pts:
        return None
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    a, b, c = zip(*pts)
    axs[0].loglog([max(x, 1e-6) for x in a], [max(x, 1e-4) for x in b], "o", ms=5)
    axs[0].axhline(TK, color="k", ls=":")
    axs[0].set_ylabel("CW |Δk/k| [%]")
    axs[1].loglog([max(x, 1e-6) for x in a], [max(x, 1e-3) for x in c], "o", ms=5, color="C2")
    axs[1].axhline(TP, color="k", ls=":")
    axs[1].set_ylabel("CW |펌프면 ΔT 변화| [mK]")
    for ax in axs:
        ax.set_xlabel("펄스 모드 (ns-TTR) |ΔT void − 기준| 피크 [mK] (results/ct_vias)")
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(FIG / "vs_pulse.png", dpi=130)
    plt.close(fig)
    return "vs_pulse.png"


# ----------------------------------------------------------------------------- document helpers
doc = Document()


def set_font(style, size, bold=False, color=None):
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.bold = bold
    if color:
        style.font.color.rgb = RGBColor(*color)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(a), FONT)


sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.0)
sec.top_margin = sec.bottom_margin = Cm(2.0)
TEXT_W = 17.0
set_font(doc.styles["Normal"], 10)
doc.styles["Normal"].paragraph_format.space_after = Pt(5)
doc.styles["Normal"].paragraph_format.line_spacing = 1.2
set_font(doc.styles["Title"], 19, bold=True, color=(0x1F, 0x3A, 0x5F))
for name, size in (("Heading 1", 14.5), ("Heading 2", 12)):
    set_font(doc.styles[name], size, bold=True, color=(0x1F, 0x3A, 0x5F))
set_font(doc.styles["List Bullet"], 10)


def p(text="", bold=False, size=None, color=None, align=None):
    para = doc.add_paragraph()
    run = para.add_run(text)
    run.bold = bold
    if size:
        run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor(*color)
    if align is not None:
        para.alignment = align
    return para


def bullets(items):
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def shade(cell, hex_fill):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcpr.append(shd)


def table(header, rows, font_size=9.0, align_right_from=1, fills=None):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(header):
        c = t.rows[0].cells[j]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(font_size)
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        shade(c, "E6ECF4")
    for i, row in enumerate(rows):
        cells = t.add_row().cells
        for j, v in enumerate(row):
            cells[j].text = ""
            r = cells[j].paragraphs[0].add_run(str(v))
            r.font.size = Pt(font_size)
            cells[j].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT if j >= align_right_from else WD_ALIGN_PARAGRAPH.LEFT
            if fills and fills[i][j]:
                shade(cells[j], fills[i][j])
    for row in t.rows:
        for c in row.cells:
            c.paragraphs[0].paragraph_format.space_after = Pt(1)
            c.paragraphs[0].paragraph_format.line_spacing = 1.0
    doc.add_paragraph()


def figure(name, caption):
    doc.add_picture(str(FIG / name), width=Cm(TEXT_W))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = p(caption, size=9, color=(0x55, 0x55, 0x55), align=WD_ALIGN_PARAGRAPH.CENTER)
    cap.paragraph_format.space_after = Pt(10)


def via_row(r):
    bp = s1.best_phase(r["lockin"]["far"], s1.SIGMA_T_MK)
    pr = PULSE.get(r["id"])
    pulse = "—" if pr is None else ("가능" if pr["detectable"] == "True" else "불가")
    face = ("펌프" if r["touches_pump_face"] else "") + ("·" if r["touches_pump_face"] and r.get("touches_far_face") else "") + ("반대" if r.get("touches_far_face") else "")
    return [r["id"], f"{r['n_components']}", f"{r['void_volume_um3']:.0f}", f"{r['largest_eq_diam_um']:.1f}", f"{r['shallowest_um']:.0f}",
            face or "—", f"{r['dk_pct']:+.3f}", f"{r['time']['pump']['max_abs_mK']:+.2f}", f"{r['time']['far']['max_abs_mK']:+.2f}",
            f"{bp['dphi']:+.2f}", f"{r['indicators']['two_face']['rel_pct']:+.2f}", pulse]


# ----------------------------------------------------------------------------- report
def build():
    REP.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    plt = setup_mpl()
    f_sig, f_tap, f_pul = fig_signals(plt), fig_taper(plt), fig_vs_pulse(plt)
    n = len(ROWS)
    dk = [r for r in ROWS if r["detect"]["k"]]
    dp = [r for r in ROWS if r["detect"]["p"]]
    either = [r for r in ROWS if r["detect"]["k"] or r["detect"]["p"]]
    touch = [r for r in ROWS if r["touches_pump_face"]]
    walls = [r["wall_s"] / 60 for r in ROWS]

    doc.add_paragraph("CT via 의 CW 투과 측정 시뮬레이션 — void 검출", style="Title")
    p(f"작성 {time.strftime('%Y-%m-%d')} · ns-TTR Simulator (CW 모드) · CT 데이터 'CT 데이터 - voxels_ml_cu_r1' · "
      "스크립트 studies/ct_vias_cw.py (계산), ct_vias_cw_report.py (이 보고서)", size=9, color=(0x55, 0x55, 0x55))
    if n < N_TOTAL:
        p(f"초안: {N_TOTAL} 개 via 중 {n} 개 계산 완료.", bold=True, color=(0xC0, 0x30, 0x30))

    doc.add_heading("1. 요약", level=1)
    p(f"CT 로 분할한 실제 TGV via {n} 개 (labels: 유리 / 구리 / void) 를 voxel 그대로 3-D 로 계산하고, 같은 via 의 void 를 구리로 채운 "
      "계산과 비교했다. 판정은 CW void 검출 스터디와 같다: k_eff (반대면·양면 프로브) |Δk/k| ≥ "
      f"3σ_k = {TK:.2f} %, 펌프면 ΔT 변화 (펌프면 프로브) ≥ 3σ_T = {TP:.1f} mK (1회 측정).")
    table(["", "via 수", "비율"], [
        ["k_eff 로 검출", f"{len(dk)}", f"{100 * len(dk) / max(n, 1):.0f} %"],
        ["펌프면 ΔT 로 검출", f"{len(dp)}", f"{100 * len(dp) / max(n, 1):.0f} %"],
        ["둘 중 하나로 검출", f"{len(either)}", f"{100 * len(either) / max(n, 1):.0f} %"],
        ["(참고) 펌프면에 닿은 void 가 있는 via", f"{len(touch)}", f"{100 * len(touch) / max(n, 1):.0f} %"],
        ["(참고) 펄스 모드 (ns-TTR) 로 검출", f"{sum(1 for r in ROWS if PULSE.get(r['id'], {}).get('detectable') == 'True')}", ""],
    ], align_right_from=1)
    if FINDINGS:
        p("핵심", bold=True)
        bullets(FINDINGS)
    if either:
        p("검출된 via", bold=True)
        table(["via", "void 수", "총 부피 [µm³]", "최대 등가 지름 [µm]", "가장 얕은 깊이 [µm]", "면에 닿음", "Δk/k [%]", "펌프 ΔT [mK]",
               "반대 ΔT [mK]", "반대 Δφ [°]", "R_th [%]", "펄스 모드"], [via_row(r) for r in either], font_size=7)

    doc.add_heading("2. 결과", level=1)
    figure(f_sig, "그림 1 — via 마다의 CW 신호와 판정선 (점선). 왼쪽: k_eff 대 void 총 부피, 오른쪽: 펌프면 ΔT 대 가장 얕은 void 깊이")
    if f_pul:
        figure(f_pul, "그림 2 — 같은 via 의 펄스 모드 (ns-TTR, 어제 계산) 신호와 CW 신호")
    if f_tap:
        figure(f_tap, "그림 3 — void 를 채운 실제 via 의 k_eff 와 이상 원통 (R 40 µm) 의 차이: 측정에서 기준 via 를 무엇으로 잡을지의 문제")
        ks = [r["k_eff"]["filled_vs_ideal_pct"] for r in ROWS]
        p(f"void 를 채운 실제 via 의 k_eff 는 이상 원통 대비 {min(ks):+.1f} … {max(ks):+.1f} % (중앙값 {statistics.median(ks):+.1f} %). "
          f"void 신호의 판정선 {TK:.2f} % 와 비교해야 할 크기다: 실제 측정에서 Δk/k 를 이상 원통 기준으로 계산하면 via 모양 차이가 void 신호로 보인다.")

    doc.add_heading("3. via 별 결과", level=1)
    p("초록 칸 = 검출. 면에 닿음: void 가 펌프면 / 반대면에 닿는 via. 반대 Δφ = 기준 진폭이 σ_T 이상인 주파수 중 최대 위상 변화. "
      "펄스 모드 = 같은 via 의 ns-TTR 판정 (results/ct_vias, 측정 조건 미확정이라 다중 void 스터디 기본값).", size=9)
    g = "DDF0DD"
    table(["via", "void 수", "총 부피 [µm³]", "최대 등가 지름 [µm]", "가장 얕은 깊이 [µm]", "면에 닿음", "Δk/k [%]", "펌프 ΔT [mK]",
           "반대 ΔT [mK]", "반대 Δφ [°]", "R_th [%]", "펄스 모드"], [via_row(r) for r in ROWS], font_size=6.5,
          fills=[[None] * 6 + [g if r["detect"]["k"] else None, g if r["detect"]["p"] else None] + [None] * 4 for r in ROWS])

    doc.add_heading("부록", level=1)
    doc.add_heading("A.1 조건", level=2)
    p(f"CW 조건은 CW void 검출 스터디와 같다: 입사 10 mW, R = 0.6 (흡수 {REF['P_abs_mW']:.1f} mW), 플랫 스팟 등가 반경 5.48 µm, 프로브 지름 8 µm 양면, "
      "관측창 20 ms, Δz 2.5 µm, lock-in 50 Hz–2 kHz 로그 9점 (스텝 응답 FFT), void 충전 k = 0.026 W/mK (공기). "
      "CT 의 펌프면은 CT z = 500 µm 끝 (어제 ns-TTR 계산과 같은 방향). 모델의 구리 영역 반경 = 구리 footprint 최대 + 1.5 µm 이고, 실제 벽과 그 사이는 "
      "voxel 그대로 유리. k_eff 역산은 측정처럼 공칭 via (R 40 µm + 유리 껍질 TLM) 를 가정한다.")
    doc.add_heading("A.2 판정 기준", level=2)
    p(f"k_eff: |Δk/k| ≥ 3σ_k = {TK:.2f} % (σ_k {SIGMA_K:.3f} %: void 없는 via 의 위상에 σ_φ = 0.5° 잡음, 400 회 역산). "
      f"펌프면 ΔT: void − 채운 via 차이의 최대 ≥ 3σ_T = {TP:.1f} mK (σ_T 6.7 mK = ΔR/R 1×10⁻⁶ / c_tr 1.5×10⁻⁴, 반사율·c_tr 에 의존). "
      "모든 Δ 는 같은 via 의 void 를 구리로 채운 계산 대비 (같은 격자) — 즉 이상적인 기준이 있을 때의 검출 한계다 (그림 3 참조).")
    doc.add_heading("A.3 계산", level=2)
    if walls:
        p(f"via 당 3-D 계산 2 회 (void 있음 / 채움). 미지수 {min(r['unknowns'] for r in ROWS):,}–{max(r['unknowns'] for r in ROWS):,}, "
          f"via 당 {min(walls):.0f}–{max(walls):.0f} 분 (중앙값 {statistics.median(walls):.0f} 분, 두 via 동시 실행). "
          f"에너지 보존 오차 최대 {max(abs(r['energy_error']) for r in ROWS):.1e}.")
    out = REP / "ct_vias_cw_report.docx"
    doc.save(out)
    print(f"{out}  ({n} vias)")


if __name__ == "__main__":
    build()
