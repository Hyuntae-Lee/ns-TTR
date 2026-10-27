"""Word report of the CW void-detection study (docs/cw-void-detection-study-plan.md §9): stage 1 (2-D, on-axis void)
and stage 2 (3-D, single off-axis void).  Reads the caches only (results/cw_void_detect/cases, stage2/cases) and never
starts a solve, so it can be rerun at any time; conditions whose search is not finished are marked "진행 중".

Outputs: results/cw_void_detect/report/{cw_void_detect_report.docx, figs/*.png, limits.csv}
Run from src:   .venv\\Scripts\\python.exe studies\\cw_void_detect_report.py
"""
from __future__ import annotations

import csv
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
import cw_void_detect_stage2 as s2  # noqa: E402

REP = s1.OUT / "report"
FIG = REP / "figs"
FONT = "Malgun Gothic"
SHAPE_LABEL = {"sphere": "구 (1:1)", "disc_1_4": "원판 1:4 (두께:지름)"}
CRIT_LABEL = {"k": "k_eff (반대면·양면 프로브)", "p": "펌프면 ΔT 변화 (펌프면 프로브)"}
R_OFFS = [0] + s2.R_OFFS_UM
DEPTHS = s2.DEPTHS2_UM

# Findings written after reading the final numbers (edited by hand; the tables below are generated).
FINDINGS: list[str] = [
    "깊이에 따라 유리한 프로브가 갈린다. 펌프면 가까이 (z 25 µm) 는 펌프면 ΔT 가 낫고 (구 27–37 µm, 원판 24–30 µm), "
    "z 100 µm 부터는 반대면·양면 프로브의 k_eff 가 낫다 (구 34–35 µm, 원판 22.5–23.5 µm). 두 프로브를 함께 쓰면 "
    "구리 안에 온전히 들어 있는 void 는 깊이와 관계없이 구 ⌀44 µm, 원판 1:4 ⌀41 µm 이상이면 검출된다 (r_off 10–30 µm 기준).",
    "k_eff 한계는 void 가 구리 안에 있는 한 축 이탈 거리에 거의 무관하다: 구는 z 100–400 µm 에서 r_off 10/20/30 µm 모두 34–35.5 µm, "
    "1단계의 축 위 값 (z 250 µm, 사다리 보간 ≈36 µm) 과도 같다. 반대면 프로브는 void 의 반경 위치를 구분하지 못한다는 뜻이기도 하다.",
    "펌프면 ΔT 한계는 깊이에 따라 빠르게 커진다 (구, r_off 20 µm: z 25 → 100 → 250 → 400 → 475 µm 에서 32 → 40 → 52 → 69 → 74 µm). "
    "또한 펌프 스팟이 축 위에 있으므로 축에서 멀수록 불리하다 (z 25 µm 에서 r_off 10 → 30 µm: 27 → 37 µm).",
    "반대면 지표의 깊이 대칭 (z ↔ L − z) 이 3-D 축 밖 void 에서도 성립한다 (구 ⌀31.4 µm, r_off 20 µm: z 25 와 475 의 Δk/k 차이 0.006 %). "
    "펌프면 쪽 (z 25) 과 반대면 쪽 (z 475) void 는 k_eff 로 구분되지 않고, 펌프면 ΔT 로만 구분된다.",
    "면 가까이 (z 25·475 µm) 에서는 k_eff 한계가 커진다 (구 41–43 µm, 원판 32–40 µm). 1단계에서 본 대로 열용량 결손 (+) 과 직렬 저항 (−) 이 "
    "상쇄되는 구간이며, Δk/k 의 부호가 + 다.",
    "유리 벽에 걸친 void (r_off 40 µm, 부피의 41–44 % 만 구리 안) 는 구리 안 부분만큼 신호가 줄어 한계가 커진다: k_eff 구 47–48 µm, "
    "원판 30 µm (면 가까이 z 25·475 µm 에서는 61 µm). 펌프면 ΔT 로는 z 400 µm 에서 79 µm, z 475 µm 에서는 탐색 범위 (80 µm) 안에서 검출되지 않는다.",
    "같은 부피면 원판 1:4 가 구보다 작은 지름에서 검출된다 (k_eff 22.5 µm 대 34 µm). 막힌 단면적이 신호를 정한다는 1단계 결과와 같다.",
    "z 475 µm 의 큰 void (지름 ≳ 50 µm) 는 반대면 밖으로 나가지 않도록 중심을 안쪽으로 옮겼다 (부록 A.5 의 z_c). "
    "그 한계는 '반대면에 닿은 void' 의 값으로 읽어야 한다. z 25 µm 도 같다.",
]


# ----------------------------------------------------------------------------- data
ST = s2.Study()
T = ST.T
REF = s1.reference_via()
SIGMA_K = REF["sigma_k_pct"]["step_fft"]
SYM, SYM_INFO = ST.symmetry()


def stage1_points(shape, z, crit):
    pts = [(r["d_eq_um"], s2.signal(r, crit)) for r in ST.stage1
           if r["shape"] == shape and abs(r["z_c_requested_um"] - z) < 1e-6]
    return sorted(pts)


def limit(shape, ro, z, crit) -> dict:
    """Search state of one condition and criterion (stage 1 supplies r_off 0, where only the ladder / reference void exist)."""
    if ro == 0:
        pts = stage1_points(shape, z, crit)
        if not pts:
            return dict(state="none")
        lo, hi = s2.bracket(pts, T[crit])
        out = dict(state="stage1", lo=lo[0] if lo else None, hi=hi[0] if hi else None)
        if lo and hi:
            out["d"] = s2._loglog_x(lo, hi, T[crit])
        return out
    return ST.result((shape, ro, z), crit)


def fmt_limit(st) -> str:
    s = st["state"]
    mir = "†" if "mirrored_from" in st else ""
    if s == "done":
        if st["kind"] == "bracket":
            return f"{st['d']:.1f}{mir}"
        return (f"≤ {s2.D_MIN_UM:g}" if st["kind"] == "below_min" else f"> {s2.D_MAX_UM:g}") + mir
    if s == "stage1":
        if st["lo"] is not None and st["hi"] is not None:
            return f"≈{st['d']:.0f} ({st['lo']:g}–{st['hi']:g})*"
        if st["hi"] is not None:
            return f"≤ {st['hi']:g}*"
        return f"> {st['lo']:g}*"
    if s == "none":
        return "—"
    if s == "sym_pending":
        return "대칭 확인 대기"
    return "진행 중"


def limit_value(st):
    """Diameter for plotting (None when not a finished bracket)."""
    if st["state"] == "done" and st.get("kind") == "bracket":
        return st["d"]
    if st["state"] == "stage1" and st.get("d") is not None:
        return st["d"]
    return None


def runs_of(shape, ro=None, z=None):
    rr = [r for r in ST.runs.values() if r["shape"] == shape and (ro is None or r["r_off_um"] == ro) and (z is None or r["z_req_um"] == z)]
    return sorted(rr, key=lambda r: (r["r_off_um"], r["z_req_um"], r["d_eq_um"]))


def hi_run(shape, ro, z, crit):
    """The smallest detected run of a condition (the upper end of the final bracket)."""
    st = limit(shape, ro, z, crit)
    zz = st.get("mirrored_from", z)
    if ro == 0 or st.get("hi") is None:
        return None
    return next((r for r in runs_of(shape, ro, zz) if r["d_eq_um"] == st["hi"]), None)


# ----------------------------------------------------------------------------- figures
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["DejaVu Sans", "Malgun Gothic"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def fig_limits(plt, shape) -> str:
    """Threshold diameter vs centre depth, one line per r_off, both criteria on the same depth axis."""
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, crit in zip(axs, ("k", "p")):
        for i, ro in enumerate(R_OFFS):
            zs, ds = [], []
            for z in DEPTHS:
                v = limit_value(limit(shape, ro, z, crit))
                if v is not None:
                    zs.append(z); ds.append(v)
            if zs:
                ax.plot(zs, ds, "o-" if ro else "s--", color=f"C{i}", label=f"r_off {ro} µm" + (" (1단계)" if ro == 0 else ""))
        ax.set_xlabel("void 중심 깊이 z [µm] (펌프면 = 0)")
        ax.set_title(CRIT_LABEL[crit] + (f"\n|Δk/k| ≥ {T['k']:.2f} %" if crit == "k" else f"\n|ΔT_pump 변화| ≥ {T['p']:.1f} mK"))
        ax.set_xticks(DEPTHS)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axs[0].set_ylabel(f"검출 최소 등가 지름 [µm] ({SHAPE_LABEL[shape]})")
    fig.tight_layout()
    name = f"limits_{shape}.png"
    fig.savefig(FIG / name, dpi=130)
    plt.close(fig)
    return name


def fig_signal(plt, shape, z) -> str | None:
    """|signal| vs diameter of all runs at one depth, per r_off, with the thresholds (the search's raw data)."""
    if not runs_of(shape, z=z):
        return None
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, crit in zip(axs, ("k", "p")):
        for i, ro in enumerate(R_OFFS):
            if ro == 0:
                pts = stage1_points(shape, z, crit)
            else:
                pts = [(r["d_eq_um"], s2.signal(r, crit)) for r in runs_of(shape, ro, z)]
            if pts:
                d, s = zip(*sorted(pts))
                ax.loglog(d, s, ("o-" if ro else "s--"), color=f"C{i}", ms=4, label=f"r_off {ro} µm" + (" (1단계)" if ro == 0 else ""))
        ax.axhline(T[crit], color="k", ls=":", lw=1)
        for a in (ax.xaxis, ax.yaxis):
            a.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5)))
            a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            a.set_minor_formatter(NullFormatter())
        ax.set_xlabel("등가 지름 d [µm]")
        ax.set_ylabel("|Δk/k| [%]" if crit == "k" else "|ΔT_pump 변화| 최대 [mK]")
        ax.set_title(f"{CRIT_LABEL[crit]}, z = {z} µm")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.tight_layout()
    name = f"signal_{shape}_z{z}.png"
    fig.savefig(FIG / name, dpi=130)
    plt.close(fig)
    return name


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
TEXT_W = 21.0 - 4.0
set_font(doc.styles["Normal"], 10)
doc.styles["Normal"].paragraph_format.space_after = Pt(5)
doc.styles["Normal"].paragraph_format.line_spacing = 1.2
set_font(doc.styles["Title"], 19, bold=True, color=(0x1F, 0x3A, 0x5F))
for name, size in (("Heading 1", 14.5), ("Heading 2", 12), ("Heading 3", 11)):
    set_font(doc.styles[name], size, bold=True, color=(0x1F, 0x3A, 0x5F))
set_font(doc.styles["List Bullet"], 10)


def p(text="", bold=False, size=None, color=None, align=None, italic=False):
    para = doc.add_paragraph()
    run = para.add_run(text)
    run.bold, run.italic = bold, italic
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


def table(header, rows, font_size=9.0, align_right_from=1, fills=None, widths_cm=None):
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
    if widths_cm:
        for row in t.rows:
            for j, w in enumerate(widths_cm):
                row.cells[j].width = Cm(w)
    for row in t.rows:
        for c in row.cells:
            c.paragraphs[0].paragraph_format.space_after = Pt(1)
            c.paragraphs[0].paragraph_format.line_spacing = 1.0
    doc.add_paragraph()
    return t


def figure(path: Path, caption, width_cm=TEXT_W):
    doc.add_picture(str(path), width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = p(caption, size=9, color=(0x55, 0x55, 0x55), align=WD_ALIGN_PARAGRAPH.CENTER)
    cap.paragraph_format.space_after = Pt(10)


def limit_table(shape, crit):
    rows, fills = [], []
    for z in DEPTHS:
        row = [f"{z}"]
        f = [None]
        for ro in R_OFFS:
            st = limit(shape, ro, z, crit)
            row.append(fmt_limit(st))
            f.append("F2F2F2" if st["state"] not in ("done", "stage1", "none") else None)
        rows.append(row)
        fills.append(f)
    table(["z [µm]"] + [f"r_off {ro}" + (" (축 위)" if ro == 0 else "") for ro in R_OFFS], rows, fills=fills, align_right_from=1)


# ----------------------------------------------------------------------------- report
def build():
    REP.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    plt = setup_mpl()
    figs_lim = {s: fig_limits(plt, s) for s in s2.SHAPES2}
    figs_sig = {(s, z): fig_signal(plt, s, z) for s in s2.SHAPES2 for z in (25, 250)}
    pending = [(s, ro, z, c) for s in s2.SHAPES2 for ro in s2.R_OFFS_UM for z in DEPTHS for c in ("k", "p")
               if limit(s, ro, z, c)["state"] not in ("done",)]
    n_runs = len(ST.runs)
    walls = [r["wall_s"] / 60 for r in ST.runs.values() if not r.get("seeded_from_timing_run")]

    doc.add_paragraph("CW 투과 측정의 void 검출 한계 — 축 위·축 밖 단일 void", style="Title")
    p(f"작성 {time.strftime('%Y-%m-%d')} · ns-TTR Simulator (CW 모드) · 계획서 docs/cw-void-detection-study-plan.md · "
      f"스크립트 studies/cw_void_detect.py (1단계), cw_void_detect_stage2.py (2단계), cw_void_detect_report.py (이 보고서)",
      size=9, color=(0x55, 0x55, 0x55))
    if pending:
        p(f"초안: 탐색이 끝나지 않은 조건·기준 {len(pending)} 개 (표에서 회색 칸).", bold=True, color=(0xC0, 0x30, 0x30))

    # 1. summary
    doc.add_heading("1. 요약 — 검출 가능한 최소 void 크기", level=1)
    p(f"구리 via (지름 80 µm, 길이 500 µm, 유리 기판) 안 단일 공기 void 를 CW 투과 측정으로 검출할 수 있는 최소 등가 지름 "
      f"(같은 부피의 구 지름) [µm]. 판정: k_eff 는 |Δk/k| ≥ 3σ_k = {T['k']:.2f} % (σ_φ = 0.5° 가정), 펌프면 ΔT 는 void 유무 차이의 최대값 ≥ "
      f"3σ_T = {T['p']:.1f} mK (1회 측정, ΔR/R 로 {s2.C_TR * T['p'] * 1e-3 * 1e6:.1f}×10⁻⁶). z = 펌프면에서 void 중심까지 깊이, "
      "r_off = 비아 축에서 void 중심까지 거리 (r_off 40 µm 는 중심이 유리 벽 위에 있어 void 의 약 절반만 구리 안).")
    for shape in s2.SHAPES2:
        for crit in ("k", "p"):
            p(f"{SHAPE_LABEL[shape]} — {CRIT_LABEL[crit]}", bold=True)
            limit_table(shape, crit)
    p("* r_off 0 은 1단계 (2-D) 결과: 지름 사다리가 있는 z 250 의 구만 보간값이고 (괄호는 사다리 구간), 나머지는 기준 구 ⌀44.5 µm 한 점에서의 "
      "부등식 (≤ 44.5 = 검출, > 44.5 = 미검출), 원판은 기준 부피 한 점. "
      f"† 반대면 지표의 z ↔ L−z 대칭으로 z {', '.join(f'{a}←{b}' for a, b in s2.MIRROR.items())} 의 값을 가져옴 (부록 A.3 의 확인 계산). "
      f"≤ {s2.D_MIN_UM:g} / > {s2.D_MAX_UM:g} = 탐색 범위 밖.", size=8.5, color=(0x55, 0x55, 0x55))
    if FINDINGS:
        p("핵심", bold=True)
        bullets(FINDINGS)

    # 2. per-series results
    doc.add_heading("2. 계열별 결과", level=1)
    for shape in s2.SHAPES2:
        doc.add_heading(f"2.{list(s2.SHAPES2).index(shape) + 1} {SHAPE_LABEL[shape]}", level=2)
        figure(FIG / figs_lim[shape], f"그림 — {SHAPE_LABEL[shape]}: 검출 한계 지름 vs 깊이 (r_off 별, 두 기준 같은 깊이 축)")
        p("검출 한계 void 에서 다른 지표가 보이는 크기: 각 조건에서 k_eff 기준을 처음 넘은 계산 (최종 구간의 위쪽 끝). "
          "초록 칸 = 그 지표로도 1회 측정에서 검출. 괄호는 검출에 필요한 조건 (위상: σ_φ 상한, ΔT: 평균 횟수 N).", size=9)
        rows, fills = [], []
        for ro in s2.R_OFFS_UM:
            for z in DEPTHS:
                if z in s2.MIRROR and SYM:
                    continue                                   # same run as z = L - z
                r = hi_run(shape, ro, z, "k")
                if r is None:
                    continue
                j = s1.judge(r, SIGMA_K)
                bp = s1.best_phase(r["lockin"]["far"], s1.SIGMA_T_MK)
                rows.append([f"{ro}", f"{z}", f"{r['d_eq_um']:.1f}", f"{r['dk_pct']:+.2f} %",
                             f"{bp['dphi']:+.2f}° @{bp['f']:.0f} ({j['phase_far']['need'].split(';')[0]})",
                             f"{r['time']['far']['max_abs_mK']:+.2f} mK ({j['dT_far']['need']})",
                             f"{r['time']['diff']['max_abs_mK']:+.1f} mK ({j['dT_diff']['need']})",
                             f"{r['time']['pump']['max_abs_mK']:+.1f} mK ({j['dT_pump']['need']})",
                             f"{r['copper_frac']:.2f}"])
                g = "DDF0DD"
                fills.append([None] * 4 + [g if j["phase_far"]["ok"] else None, g if j["dT_far"]["ok"] else None,
                                           g if j["dT_diff"]["ok"] else None, g if j["dT_pump"]["ok"] else None, None])
        if rows:
            table(["r_off", "z", "d [µm]", "Δk/k", "반대면 Δφ [°] @f [Hz]", "반대면 ΔT", "양면 차 ΔT", "펌프면 ΔT", "구리 안 분율"], rows,
                  font_size=7.5, align_right_from=2, fills=fills, widths_cm=[1.0, 1.0, 1.3, 1.5, 3.4, 2.6, 2.6, 2.4, 1.2])
        for z in (25, 250):
            if figs_sig[(shape, z)]:
                figure(FIG / figs_sig[(shape, z)], f"그림 — {SHAPE_LABEL[shape]}, z = {z} µm: 계산한 모든 지름의 신호와 판정선 (점선)")

    # appendix
    doc.add_heading("부록", level=1)
    doc.add_heading("A.1 고정 조건", level=2)
    p(f"입사 10 mW, R = 0.6 (흡수 {REF['P_abs_mW']:.1f} mW), 플랫 스팟 등가 반경 5.48 µm, 프로브 지름 8 µm 양면, L = 500 µm, R_cu = 40 µm "
      f"(유리 껍질 = fused silica), 외곽 반경 {REF['R_out_um']:.0f} µm (f_min 50 Hz), 관측창 20 ms (= t*), Δz 2.5 µm, Δt 성장률 1.05, "
      "lock-in 50 Hz–2 kHz 로그 9점, void 충전 k = 0.026 W/mK (공기). 이탈 방위각 θ = 0 고정 (펌프·프로브 스팟이 원형·중심 정렬이라 결과는 θ 와 무관). "
      "원판 1:4 = 두께/지름 0.25 인 회전 타원체 (축 방향이 두께), 등가 지름은 같은 부피의 구 지름. "
      "void 가 면 밖으로 나가는 경우 중심 깊이를 면 안쪽으로 옮김 (표의 z 는 요청값, 실제 중심은 부록 A.5 의 z_c).")
    doc.add_heading("A.2 판정 기준과 근거", level=2)
    table(["지표", "기준", "가정"], [
        ["k_eff (반대면 lock-in 위상 → 유리 껍질 TLM 역산)", f"|Δk/k| ≥ 3σ_k = {T['k']:.2f} %",
         f"σ_k = {SIGMA_K:.3f} %: void 없는 via 의 스텝 FFT 경로 위상에 σ_φ = 0.5° 가우시안 잡음, 400 회 역산"],
        ["펌프면 ΔT 변화", f"max |ΔT_void − ΔT_base| ≥ 3σ_T = {T['p']:.1f} mK",
         f"σ_T = {s1.SIGMA_T_MK} mK (ΔR/R 잡음 1×10⁻⁶ / c_tr {s2.C_TR:.1e} /K); R·c_tr 에 의존"],
        ["반대면 Δφ (참고)", "기준 진폭 ≥ σ_T 인 주파수에서 |Δφ| ≥ 1.5°", "σ_φ = 0.5°"],
        ["반대면·양면 차 ΔT (참고)", f"≥ {T['p']:.1f} mK, N 회 평균 시 N = (3σ_T / 신호)²", "σ_T 동일"],
    ], align_right_from=9)
    p("모든 Δ 는 같은 격자의 void 없는 via 대비다. 3-D 계산에서 기준 via 는 같은 r–z 격자의 2-D 계산 (solver.baseline_config) 이며, "
      "void 를 구리로 채운 3-D 계산과 k_eff 가 1e-11 까지 같다 (399.84617 W/mK 양쪽; results/cw_void_detect/stage2_timing). "
      "3-D 의 lock-in 데이터는 스텝 응답 FFT 경로뿐이므로 σ_k 도 그 경로 값을 쓴다 (1단계 혼합 경로 값과 같은 0.298 %).")
    doc.add_heading("A.3 깊이 대칭 확인 (반대면 지표)", level=2)
    if SYM is None:
        p(f"아직 계산되지 않음: {SYM_INFO}.")
    else:
        a, b, d = SYM_INFO
        p(f"구, r_off {s2.SYM_CHECK[1]} µm, d {d:g} µm: z {s2.SYM_CHECK[2]} 에서 Δk/k {a:+.4f} %, z {s2.SYM_CHECK[3]} 에서 {b:+.4f} % "
          f"(차이 {abs(a - b):.4f} %, 허용 {s2.SYM_TOL_PCT} %) → {'성립: z 400·475 의 k_eff 한계는 z 100·25 값을 씀 (†).' if SYM else '불성립: 모든 깊이에서 k_eff 를 따로 탐색.'}")
    doc.add_heading("A.4 탐색 방법과 계산 시간", level=2)
    bullets([
        f"조건 (형태 × r_off × z) 마다 검출 경계 [미검출 최대 지름, 검출 최소 지름] 을 폭 ≤ {s2.TOL_UM:g} µm 까지 좁히고, 한계는 그 구간 안의 log-log 보간값. "
        "다음 지름은 구간 양 끝의 log-log 보간 (|신호| ∝ d^p) 으로 고르고, 5 회째부터는 이분. 두 기준이 한 조건의 계산을 공유.",
        f"탐색 범위 {s2.D_MIN_UM:g}–{s2.D_MAX_UM:g} µm, 조건당 최대 {s2.MAX_RUNS} 회. 정확도는 줄이지 않았다 (관측창 20 ms, Δz 2.5 µm 그대로).",
        f"3-D 계산 {n_runs} 회, 미지수 {min(r['unknowns'] for r in ST.runs.values()):,}–{max(r['unknowns'] for r in ST.runs.values()):,}, "
        f"한 회 {min(walls):.1f}–{max(walls):.1f} 분 (중앙값 {statistics.median(walls):.1f} 분, 두 개 동시 실행)." if walls else "",
        "원판 1:4, r_off 40 µm, z 25 µm 는 조건당 9 회 한도에 걸려 4 회를 따로 더 계산했다 (d 61.4, 37.5, 38.6, 38.0 µm). "
        "지름이 커지면 void 가 펌프면 밖으로 나가지 않도록 중심이 안쪽으로 옮겨져 Δk/k 가 지름에 단조롭지 않다 (− → + 로 부호가 바뀌고 66.8 µm 에서 최대). "
        "k_eff 는 61.4–79.3 µm 에서 검출되며, 표의 한계는 그 아래 끝이다.",
        "솔버 수정 (2026-10-27, solver3d._drop_roundoff): 축을 품는 void 는 θ 격자가 균일해 조대 공간 행렬 P^T A P 의 84 % 가 반올림 잔여 (~1e-17) 였고 "
        "SuperLU 분해가 dt 마다 80–270 s 걸렸다. |a_ij| < 1e-12·√(a_ii a_jj) 를 버리자 한 회 85–114 분 → 2–3 분, k_eff 차이 ≤ 3e-11 (축 밖 void 는 비트 단위 동일).",
    ])
    doc.add_heading("A.5 계산 목록", level=2)
    p("ΔT 는 관측창 안 void − 기준 차이의 최대값, ΔR/R = c_tr·ΔT, 반대면 Δφ 는 기준 진폭이 σ_T 이상인 주파수 중 최대. 두 판정 기준 열은 Δk/k 와 펌프 ΔT.", size=9)
    for shape in s2.SHAPES2:
        rr = runs_of(shape)
        if not rr:
            continue
        p(SHAPE_LABEL[shape], bold=True)
        rows, fills = [], []
        for r in rr:
            bp = s1.best_phase(r["lockin"]["far"], s1.SIGMA_T_MK)
            rows.append([f"{r['r_off_um']:g}", f"{r['z_req_um']:g}", f"{r['z_c_um']:.1f}", f"{r['d_eq_um']:.1f}", f"{r['r_half_um']:.1f}/{r['t_um']:.1f}",
                         f"{r['copper_frac']:.2f}", f"{r['dk_pct']:+.3f}", f"{r['time']['pump']['max_abs_mK']:+.2f}",
                         f"{r['dRR_1e6']['pump']['max_abs']:+.2f}", f"{r['time']['far']['max_abs_mK']:+.2f}", f"{bp['dphi']:+.2f}/{bp['f']:.0f}",
                         f"{r['indicators']['two_face']['rel_pct']:+.2f}", f"{r['unknowns'] / 1e3:.0f}k", f"{r['wall_s'] / 60:.1f}"])
            g = "DDF0DD"
            fills.append([None] * 6 + [g if abs(r["dk_pct"]) >= T["k"] else None, g if abs(r["time"]["pump"]["max_abs_mK"]) >= T["p"] else None] + [None] * 6)
        table(["r_off", "z", "z_c", "d", "r_half/두께", "Cu", "Δk/k [%]", "펌프 ΔT [mK]", "펌프 ΔR/R [1e-6]", "반대 ΔT [mK]",
               "반대 Δφ [°]/f", "R_th [%]", "미지수", "분"], rows, font_size=6.5, align_right_from=0, fills=fills)
    p("초록 칸 = 검출 (Δk/k ≥ 3σ_k, 펌프면 ΔT ≥ 3σ_T). 시간 85 분 이상은 솔버 수정 전 계산. z_c ≠ z 는 void 가 면 밖으로 나가지 않도록 중심을 옮긴 경우.", size=8.5)

    out = REP / "cw_void_detect_report.docx"
    doc.save(out)
    with open(REP / "limits.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["shape", "r_off_um", "z_um", "criterion", "state", "limit_um", "lo_um", "hi_um", "mirrored_from"])
        for s in s2.SHAPES2:
            for ro in R_OFFS:
                for z in DEPTHS:
                    for c in ("k", "p"):
                        st = limit(s, ro, z, c)
                        w.writerow([s, ro, z, c, st["state"] + (f":{st['kind']}" if "kind" in st else ""),
                                    f"{st['d']:.2f}" if st.get("d") is not None and st["state"] in ("done", "stage1") else "",
                                    st.get("lo") or "", st.get("hi") or "", st.get("mirrored_from", "")])
    print(f"{out}  ({n_runs} runs, {len(pending)} condition-criteria pending)")


if __name__ == "__main__":
    build()
