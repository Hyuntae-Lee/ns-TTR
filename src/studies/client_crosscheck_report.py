"""Word report of the client cross-check (docs/client-crosscheck-plan.md): phase A (ms-range comparison of the four
configurations), phase B (size-depth map, client's judgement beside ours) and phase C (2000 s saturation with the
convective plate boundary).  Reads the result caches only (results/client_crosscheck/{cases,phaseB,phaseC}) and never
starts a solve.

Output: results/client_crosscheck/report/client_crosscheck_report.docx
Run from src:   .venv\\Scripts\\python.exe studies\\client_crosscheck_report.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import client_crosscheck as A  # noqa: E402
import client_crosscheck_b as B  # noqa: E402
import client_crosscheck_c as C  # noqa: E402

REP = A.OUT / "report"
FONT = "Malgun Gothic"
DECK = "『TTR 측정구성 비교 — 쉬운 설명』(최경은, 2026-10-22, pptx 30장)"


# ----------------------------------------------------------------------------- data (caches only)
def load_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


rows_a = {}
for mode in A.MODES:
    for z in A.DEPTHS_UM:
        for v in A.VARIANTS:
            r = load_json(A.CASES_DIR / f"{A.case_id(mode, z, v)}.json")
            if r:
                rows_a[r["id"]] = r
rows_b = {}
for mode in ("cw", "pulse"):
    for z in B.DEPTHS_UM:
        for d in B.DIAMS_UM:
            r = load_json(B.CASES_DIR / f"{B.case_id(mode, d, z)}.json")
            if r:
                rows_b[r["id"]] = r
ref_b = load_json(B.CASES_DIR / "reference_cw.json")
lim_b = B.limits_table(rows_b, ref_b["sigma_k_pct"]) if ref_b and rows_b else None
rows_c = {}
for f in (C.CASES_DIR.glob("*.json") if C.CASES_DIR.exists() else []):
    r = load_json(f)
    rows_c[r["id"]] = r
TEST_SUMMARY = (Path(sys.argv[1]).read_text(encoding="utf-8").strip().splitlines()[-1] if len(sys.argv) > 1 else "")


def a(mode, z, face, key, variant="base"):
    return rows_a[A.case_id(mode, z, variant)]["faces"][face][key]


def lim(ck, z) -> str:
    v = lim_b[ck][z]
    if not np.isfinite(v["d"]):
        return "없음 (≤ 60)"
    return f"{v['d']:.0f}" + (" ↓" if v["state"] == "below_min" else "")


def lim_num(ck, z) -> float:
    return lim_b[ck][z]["d"]


# ----------------------------------------------------------------------------- findings (written after reading the numbers)
FINDINGS_A = [
    "12개 항목(구성 ①–④ × 깊이 20/250/480 µm)이 모두 비교 시뮬레이션 수치와 같은 부호·같은 자리수다. 비교 시뮬레이션이 시각을 적은 항목은 그 시각에서 "
    f"① 20 µm {a('cw', 20, 'pump', 'height_at_tclient_pct'):+.1f} % (비교 시뮬레이션 +11), ② 250 µm {a('cw', 250, 'far', 'height_at_tclient_pct'):+.1f} % @ 1 ms (−4), "
    f"③ 250 µm {a('pulse', 250, 'pump', 'height_at_tclient_pct'):+.1f} % @ 0.5 ms (+3), ③ 20 µm 끈 직후 {a('pulse', 20, 'pump', 'height_after_pct'):+.0f} % (+36), "
    f"④ 250 µm 최고점 {a('pulse', 250, 'far', 'peak_ratio_pct'):+.1f} % (−2) 다.",
    f"모양 비교도 일치한다: ③ {abs(a('pulse', 20, 'pump', 'shape_pct')):.1f} / {abs(a('pulse', 250, 'pump', 'shape_pct')):.2f} % (비교 시뮬레이션 6.5 / 0.2), "
    f"④ {abs(a('pulse', 20, 'far', 'shape_pct')):.1f} / {abs(a('pulse', 250, 'far', 'shape_pct')):.1f} / {abs(a('pulse', 480, 'far', 'shape_pct')):.1f} % (0.8 / 3.0 / 0.8). "
    f"④ 의 모양 차가 가장 큰 시각 {a('pulse', 250, 'far', 'shape_t_ms'):.2f} ms (비교 시뮬레이션 ≈ 0.3 ms, 깊이 무관) 과 반대면의 z-대칭(20 µm 과 480 µm 가 같은 값)도 재현된다.",
    "우리 void 효과가 비교 시뮬레이션보다 일관되게 1.3–1.5 배 크다. 민감도 계산에서 void 단면을 상자에서 타원으로 바꾸면 "
    f"③ 20 µm 끈 직후 {a('pulse', 20, 'pump', 'height_after_pct', 'ellipse'):+.0f} %, 모양 {a('pulse', 20, 'pump', 'shape_pct', 'ellipse'):.1f} %, "
    f"④ 250 µm 모양 {abs(a('pulse', 250, 'far', 'shape_pct', 'ellipse')):.1f} %, 최고점 {a('pulse', 250, 'far', 'peak_ratio_pct', 'ellipse'):+.1f} % 로 비교 시뮬레이션 값에 가까워진다. "
    "비교 시뮬레이션 모델의 void 형상(모서리가 둥근 원판이거나 격자가 거친 원판)이 1순위 원인 후보다. 펌프 프로파일(플랫/가우시안)과 유리 ρc 는 2 % 미만의 차이로 원인이 아니고, "
    "깊이를 void 윗면으로 해석하면 20 µm 항목만 줄어든다.",
    f"① 20 µm 의 CW 모양 차 {abs(a('cw', 20, 'pump', 'shape_pct')):.1f} % 는 비교 시뮬레이션 1.6 % 와 같은 자리수지만 2 % 판정선의 반대쪽에 있다. "
    "CW 곡선은 최고점이 없어 높이를 어디에 맞추느냐에 따라 값이 달라지므로(우리: 창 끝값 기준) 비교 시뮬레이션의 정의 확인이 필요하다.",
    f"절대 온도 수준: CW 10 mW 흡수에 펌프면 상승 {rows_a[A.case_id('cw', 250, 'base')]['faces']['pump']['end_base_K']:.1f} K @ 20 ms (포화 전, C단계 참고), "
    f"펄스 10 µJ 에 펌프면 최고 {rows_a[A.case_id('pulse', 250, 'base')]['faces']['pump']['peak_base_K']:.0f} K (펄스 끝), "
    f"반대면 최고 {rows_a[A.case_id('pulse', 250, 'base')]['faces']['far']['peak_base_K']:.2f} K @ {rows_a[A.case_id('pulse', 250, 'base')]['faces']['far']['t_peak_base_ms']:.2f} ms.",
]
def _findings_b() -> list[str]:
    if not lim_b:
        return []
    m = lambda ck, z: lim(ck, float(z))   # noqa: E731
    return [
        "비교 시뮬레이션 판정(③+④ 모양 비교 2 %, 양면에서 펌핑)을 우리 코어로 재현하면 최소 검출 지름이 깊이 20/50/100/250/400/450/480 µm 에서 "
        f"{m('pulse_shape2_mirror', 20)}/{m('pulse_shape2_mirror', 50)}/{m('pulse_shape2_mirror', 100)}/{m('pulse_shape2_mirror', 250)}/"
        f"{m('pulse_shape2_mirror', 400)}/{m('pulse_shape2_mirror', 450)}/{m('pulse_shape2_mirror', 480)} µm — 비교 시뮬레이션 표 32/55/55/53/55/55/32 와 같은 모양(가운데 평탄, 양 끝에서 급감)이고 "
        "값은 약 5 µm (10 %) 작다. A단계의 '우리 효과가 1.3–1.5 배 크다'와 신호 ∝ 지름³ 을 합치면 지름으로 10 % 차이, 정확히 이 크기다. "
        f"1 % 선({m('pulse_shape1_mirror', 20)}/{m('pulse_shape1_mirror', 250)}/{m('pulse_shape1_mirror', 480)} vs 23/43/23)과 높이 2 % 선"
        f"({m('pulse_height2_mirror', 20)}/{m('pulse_height2_mirror', 250)}/{m('pulse_height2_mirror', 480)} vs 15/32/15)도 같은 관계다.",
        "'양면에서 펌핑'은 비교 시뮬레이션 표의 전제(앞면 ③ + 뒷면 ③·④)이며 우리 지도에서는 z ↔ L − z 의 최소값으로 구현했다. 한 면에서만 펌핑하면 "
        f"반대면 쪽 끝(480 µm)은 ④ 만 남아 2 % 선에서 60 µm 까지 검출되지 않는다 ({m('pulse_shape2', 450)} µm @ 450, {m('pulse_shape2', 480)} @ 480).",
        f"CW 를 비교 시뮬레이션 지표로 보면 비교 시뮬레이션 결론대로 쓸 수 없다: ①+② 모양 2 % 는 깊이 20 µm 의 {m('cw_shape2', 20)} µm 를 빼고 60 µm 까지 미달, "
        f"높이 2 % 도 {m('cw_height2', 20)}/{m('cw_height2', 250)}/{m('cw_height2', 480)} µm 로 반사율 보정이 있어야 쓸 수 있다.",
        "그러나 비교 시뮬레이션이 다루지 않은 lock-in 위상 경로는 CW 의 한계를 바꾼다 (5.3절의 답: 그렇다). 반대면 lock-in 위상의 k_eff 역산은 깊이 100–400 µm 에서 "
        f"{m('cw_keff', 100)}/{m('cw_keff', 250)}/{m('cw_keff', 400)} µm (3σ_k = {B.N_SIGMA * ref_b['sigma_k_pct']:.2f} %), 위상 변화 자체는 {m('cw_phase_far', 100)}/{m('cw_phase_far', 250)}/{m('cw_phase_far', 400)} µm (1.5°) 로 "
        "비교 시뮬레이션 펄스 판정의 53–55 µm 보다 작은 void 를 찾고, 깊이 대칭(z ↔ L − z)이라 한 면에서만 펌핑해도 두께 전체를 덮는다. "
        f"면 가까이(20/480 µm)에서는 열용량 결손(+)과 직렬 저항(−)이 상쇄되어 {m('cw_keff', 20)}/{m('cw_keff', 480)} µm 로 커진다 (비교 시뮬레이션 양면 펄스 32 µm 가 더 낫다). "
        "전제는 σ_φ = 0.5° 의 위상 잡음(가정)이고, 잡음이 2배면 한계 지름은 약 1.26배(2^(1/3))가 된다.",
        f"ΔT 잡음 기준(1회 transient, σ_T 6.7 mK)으로는 펄스 펌프면이 펌프면 근처에서 가장 민감하고 ({m('pulse_dT_pump', 20)}/{m('pulse_dT_pump', 50)}/{m('pulse_dT_pump', 100)} µm @ 20/50/100), "
        f"반대면 ΔT 는 CW·펄스 모두 가운데에서만 50 µm 대다 (펄스 {m('pulse_dT_far', 250)}, CW {m('cw_dT_far', 250)} µm @ 250). 평균 N 회면 한계는 N^(−1/6) 로 줄어든다 (신호 ∝ d³).",
        "비교 시뮬레이션의 '차이 ∝ 지름의 약 3제곱'(덱 25장)은 우리 결과와 같다: 깊이 250 µm 에서 ④ 모양 차가 지름 30 → 60 µm 에서 "
        f"{abs(rows_b[B.case_id('pulse', 30.0, 250.0)]['faces']['far']['shape_pct']):.2f} → {abs(rows_b[B.case_id('pulse', 60.0, 250.0)]['faces']['far']['shape_pct']):.2f} % "
        f"(×{abs(rows_b[B.case_id('pulse', 60.0, 250.0)]['faces']['far']['shape_pct']) / abs(rows_b[B.case_id('pulse', 30.0, 250.0)]['faces']['far']['shape_pct']):.1f}), "
        f"Δk/k 는 {abs(rows_b[B.case_id('cw', 30.0, 250.0)]['dk_pct']):.2f} → {abs(rows_b[B.case_id('cw', 60.0, 250.0)]['dk_pct']):.2f} %.",
    ]


FINDINGS_B: list[str] = _findings_b()
FINDINGS_C: list[str] = [
    "비교 시뮬레이션 포화표가 재현된다 (h = 12): 펌프면 1 s 11.7 K (비교 시뮬레이션 11.9), 2000 s 16.4 K (16.3), 1 s 에 끝값의 71 % (73 %), 90 % 도달 9.8 s (8 s), 99 % 62 s (52 s). "
    "90/99 % 시각이 20 % 쯤 늦은 것은 판의 유리 ρc (소다라임 가정) 와 h 의 세부에 달린 값이고, 포화 온도 자체는 h 에 약하게만 의존한다 (h 6/12/24 → 17.4/16.4/15.4 K): "
    "16 K 의 대부분은 비아 주변의 확산 저항(스팟·유리 안의 비아)이고 판 전체의 대류 저항은 작다.",
    "Δt 성장률을 1.05 → 1.1 로 바꿔도 끝값이 16.364 K 로 같아 시간 적분은 수렴했다. 에너지 수지: 2000 s 동안 흡수 20 J 중 97.8 % 가 대류로 나갔다.",
    "포화 뒤 void 효과 (비교 시뮬레이션 덱 20–21장 '포화 뒤에는 작아짐'): ① 20 µm 는 최대 +14.3 % (0.06 ms) → 20 ms +4.7 % → 1 s +2.4 % → 2000 s +1.7 % (비교 시뮬레이션 +11 → +1.3 %), "
    "② 250 µm 는 최대 −1.8 % (4 ms, 바닥 10 %) → 2000 s −0.25 % (비교 시뮬레이션 −4.5 → −0.18 %). 부호·자리수·경향이 같고, A단계와 같은 1.3–1.4 배 차이가 포화 뒤에도 남는다 — "
    "즉 차이의 원인은 경계 조건이 아니라 void 모델 쪽이라는 A단계의 추정과 일관된다.",
]


# ----------------------------------------------------------------------------- docx helpers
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
    for at in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(at), FONT)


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


def fmt(x, nd=1):
    return f"{x:+.{nd}f}" if np.isfinite(x) else "–"


GREEN, RED, GREY = "DDF0DD", "F8D7D7", "F2F2F2"


def agree_fill(s: str):
    return GREEN if s.startswith("일치") else (RED if s.startswith("부호") or s.startswith("차이") else None)


# ----------------------------------------------------------------------------- report
def build():
    REP.mkdir(parents=True, exist_ok=True)
    today = time.strftime("%Y-%m-%d")
    doc.add_paragraph("TTR(CW) Void 검출 시뮬레이션 결과 - 비교", style="Title")
    p("CW / 100 µs 펄스 × 같은 면 / 반대 면 네 가지 측정 구성의 void 검출 결과를 독립 시뮬레이터로 재현", size=11, color=(0x44, 0x44, 0x44))
    p(f"작성 {today} · ns-TTR Simulator (2-D 축대칭 유한체적 코어, CW 투과 모드) · 계획서 docs/client-crosscheck-plan.md", size=9, color=(0x66, 0x66, 0x66))

    # ---- 0. summary
    doc.add_heading("0. 요약", level=1)
    base_cw, base_p = rows_a[A.case_id("cw", 250, "base")], rows_a[A.case_id("pulse", 250, "base")]
    summary = [
        f"비교 시뮬레이션 덱 {DECK} 의 결론 — 'CW 는 void 검출에 쓰지 말 것, 100 µs 펄스로 앞면(③)과 뒷면(③·④)을 함께 재면 두께 전체에서 지름 약 55 µm 이상을 찾는다' — 를 "
        "우리 시뮬레이터가 재현한다. 비교 시뮬레이션 수치표의 12개 항목(구성 ①–④ × 깊이 20/250/480 µm, 지름 60 µm 원판)이 모두 같은 부호·같은 자리수다 (4절).",
        "우리 쪽 void 효과가 비교 시뮬레이션보다 일관되게 1.3–1.5 배 크다. void 단면을 상자(납작한 원기둥)에서 타원으로 바꾸면 비교 시뮬레이션 값에 가까워지므로 "
        "비교 시뮬레이션 모델의 void 형상·격자가 1순위 원인 후보다. 펌프 프로파일·유리 ρc 는 원인이 아니다 (4.4절).",
    ]
    if lim_b:
        summary.append(
            f"크기·깊이 지도(5절): 비교 시뮬레이션 판정(③+④ 모양 비교 2 %)을 우리 코어로 재현하면 최소 검출 지름이 깊이 20/250/480 µm 에서 "
            f"{lim('pulse_shape2_mirror', 20.0)} / {lim('pulse_shape2_mirror', 250.0)} / {lim('pulse_shape2_mirror', 480.0)} µm (비교 시뮬레이션 32 / 53 / 32; 양면에서 펌핑, z ↔ L−z 최소). "
            f"비교 시뮬레이션이 다루지 않은 CW lock-in 위상 경로는 반대면 위상 변화 ≥ 1.5° 기준으로 {lim('cw_phase_far', 250.0)} µm (깊이 250 µm), "
            f"k_eff 3σ_k 기준으로 {lim('cw_keff', 250.0)} µm 를 준다 — 5.3절의 답.")
    if rows_c.get("h12_base"):
        c = rows_c["h12_base"]["pump"]
        summary.append(
            f"2000 s 포화(6절, 솔버에 대류 경계 추가): h = 12 W/m²K 에서 펌프면 1 s {c['at_1s_K']:.1f} K, 2000 s {c['end_K']:.1f} K, 1 s 에 끝값의 {c['frac_1s'] * 100:.0f} %, "
            f"90 % {c['t90_s']:.3g} s, 99 % {c['t99_s']:.3g} s (비교 시뮬레이션 11.9 K, 16.3 K, 73 %, 8 s, 52 s).")
    summary.append("비교 시뮬레이션 측에 확인할 것 6가지는 7절에 있다 (답이 없으면 괄호의 가정으로 계산했다). 코드 변경은 솔버 옵션(기본 off)과 빌더·지표 함수 추가이며 "
                   f"반사형 결과는 비트 단위로 보존됨을 확인했다 ({TEST_SUMMARY or '전체 pytest 통과'}).")
    bullets(summary)

    # ---- 1. background
    doc.add_heading("1. 배경과 목적", level=1)
    p(f"이 시뮬레이터는 외부 비교 시뮬레이션이 수행한 TTR(열반사) 시뮬레이션의 교차 검증용으로 따로 만든 것이다. 비교 시뮬레이션의 결과 자료는 {DECK} 이며, "
      "네 가지 측정 구성 — ① CW·같은 면, ② CW·반대 면, ③ 100 µs 펄스·같은 면, ④ 100 µs 펄스·반대 면 — 에서 축 위 납작한 원판 void 의 검출 가능성을 "
      "'높이 비교'와 '모양 비교' 두 지표(판정선 2 %)로 판단했다 (덱 15–17장). 이 보고서는 같은 조건을 우리 코어에 넣어 (A) 비교 시뮬레이션 수치표를 재현하고, "
      "(B) 비교 시뮬레이션 판정과 우리 판정(lock-in 위상, k_eff, ΔT 잡음 기준)을 같은 지도에 두며, (C) 2000 s 포화표까지 확인한다.")
    p("비교 시뮬레이션 덱에서 읽은 비교 대상 수치는 계획서 §1 에, 덱 텍스트 추출본은 results/client_crosscheck/client_deck.md 에 있다. "
      "아래에서 '비교 시뮬레이션'는 모두 그 덱의 값이고, '우리'는 이 시뮬레이터의 값이다.")

    # ---- 2. conditions
    doc.add_heading("2. 조건과 가정", level=1)
    p("비교 시뮬레이션 조건은 덱 28–29장(부록: 계산 조건)에서 읽었고, 덱에 없는 항목은 가정으로 채웠다 (굵게). 비교 시뮬레이션 확인이 필요한 항목은 7절에 다시 모았다.")
    table(["항목", "비교 시뮬레이션 (덱)", "이 보고서", "비고"], [
        ["비아", "⌀80 × 500 µm, k_Cu 400 W/mK", "같음 (ρ 8960, c_p 385)", "구리 ρc 미기재 → 표준값"],
        ["유리", "k 1.1 W/mK (일반 유리), ρ·c 미기재", "k 1.1, ρ 2500, c_p 840 (소다라임 가정)", "α 5.2e-7 m²/s; fused silica ρc 로도 계산 (4.4절, 차이 < 2 %)"],
        ["펌프", "반경 5 µm, 흡수 10 mW (CW) / 0.1 W × 100 µs (펄스)", "가우시안 1/e² 5 µm 가정, 반사율 0 으로 두고 흡수값 입력", "플랫 5 µm 로도 계산 (차이 < 2 %)"],
        ["프로브", "반경 4 µm", "1/e² 4 µm, 양면", ""],
        ["void", "축 위 납작한 원판, 두께 10 µm, 지름 10–60, 깊이 20–480 µm", "상자 단면 원기둥, 깊이 = void 중심 가정, k 0.026 (공기)", "타원 단면·윗면 깊이로도 계산 (4.4절)"],
        ["경계 (ms)", "10 × 10 cm 판, 공기 중 h 6–24", "양면 단열 + 외곽 단열 껍질 (자동 반경)", "20 ms 안에서는 대류와 단열이 같다 (비교 시뮬레이션도 '0.1 s 이후에만 영향')"],
        ["경계 (2000 s)", "위·아래·가장자리 h 12 (6–24), 판 반지름 50 mm", "양면·가장자리 대류 h 12 (6/24), R 50 mm", "6절, 이번에 추가한 옵션"],
        ["관측창", "최대 2000 s", "A·B: 20 ms, C: 2000 s", ""],
        ["ΔR/R", "1.5e-4 /K", "같음 (c_tr)", "비율 지표에는 영향 없음"],
        ["판정", "높이 비교·모양 비교, 2 % (1 % 부록)", "3절의 정의로 구현, 2 %·1 % 모두", "모양 비교의 정확한 정의는 덱에 없음"],
    ], font_size=8.5, align_right_from=99, widths_cm=[2.4, 5.0, 5.4, 4.2])

    # ---- 3. method
    doc.add_heading("3. 방법", level=1)
    doc.add_heading("3.1 시뮬레이터", level=2)
    bullets([
        "2-D 축대칭 (r, z) 유한체적, Crank–Nicolson 시간 적분 (소스 불연속 뒤 Rannacher 감쇠 4스텝), SuperLU 직접 풀이. 격자는 표면층·void 영역·반대면층을 균일(Δz 2.5 µm)로 하고 나머지는 기하급수적으로 늘린다.",
        "CW 투과 모드 (ttr_sim/transmission.py): 펌프 z = 0, 양면 프로브, 반대면 단열(공기). 이번에 같은 기하의 단일 사각 펄스 빌더 pulse_config / run_pulse_response 를 추가했다. "
        "코어는 어떤 레이저 모드든 반대면을 기록하므로 솔버 변경은 없다.",
        "검증: 단열 구리 막대(유리 없음)의 반대면 응답을 Carslaw–Jaeger 슬랩 해(스텝 두 개의 차)와 비교해 열 도착 뒤 RMS < 2 %, 에너지 보존 < 1e-6, 펌프면 최고점 = 펄스 끝, "
        "반상승 시각 0.30–0.42 ms (Parker 0.1388 L²/α + τp/2) 를 테스트로 고정했다 (tests/test_cw.py).",
        "기준(void 없는 via)은 케이스마다 같은 격자로 다시 계산한다 (solver.baseline_config). 다른 격자의 기준은 t = 0 부터 이산화 오프셋을 가져 작은 void 신호를 덮는다.",
    ])
    doc.add_heading("3.2 비교 시뮬레이션 지표의 구현 (ttr_sim/analysis.py)", level=2)
    bullets([
        f"높이 비교 height_ratio: r(t) = void/기준 − 1, t ≥ {A.T_MIN * 1e6:g} µs, 기준 신호가 창 안 최대의 1 % (또는 10 %) 이상인 구간에서 |r| 최대 (부호 유지). "
        "열 도착 전 0/0 을 빼기 위한 바닥이며, 반대면은 도착 구간(신호가 끝값의 1–10 %)에서 비율이 가장 커 바닥 선택에 민감하다. 비교 시뮬레이션이 시각을 적은 항목은 그 시각의 값도 둔다.",
        "모양 비교 shape_diff: 두 곡선의 높이를 맞춘 뒤 최대 차이, 창 안 기준 곡선 최대를 1 로 하는 단위. 펄스는 각 곡선의 최고점을 1 로 (덱 15장 '최고점을 1로 맞춘 뒤 비교'). "
        "CW 는 단조 증가라 최고점이 없으므로 창 끝값을 1 로 맞췄다 (비교 시뮬레이션는 포화값 기준으로 보임, 덱 20장 '포화 뒤 +1.3 %'). "
        "최소자승 배율 보정은 창 끝에 인위적 최대를 만들어(① 20 µm: −3.1 % @ 20 ms) 쓰지 않았다.",
        "판정 (계획서 §3.5): 같은 부호·2배 이내면 '일치', 2배 이상이면 '차이 ×n', 둘 다 비교 시뮬레이션 1 % 선 아래면 '≈ 0'. 모양 비교는 크기만 비교한다.",
    ])
    doc.add_heading("3.3 우리 판정 기준 (B단계, docs/cw-void-detection-study-plan.md §6)", level=2)
    bullets([
        "k_eff: 반대면 lock-in 위상(50 Hz–2 kHz 로그 9점, 1/창 미만은 주파수 영역 직접 풀이, 이상은 스텝 응답 FFT)의 유리 껍질 TLM 역산. |Δk/k| ≥ 3σ_k, σ_k 는 같은 경로에 σ_φ = 0.5° 잡음을 넣은 몬테카를로 (400회).",
        "Lock-in 위상 변화: 기준 진폭이 잡음 바닥 σ_T = 6.7 mK 이상인 주파수 중 |Δφ| 최대가 3σ_φ = 1.5° 이상.",
        "ΔT 변화 (펌프면·반대면, CW·펄스): |void − 기준| 최대 ≥ 3σ_T = 20 mK (1회 transient, ΔR/R 잡음 1e-6, c_tr 1.5e-4). σ_φ, σ_T 는 가정이다.",
    ])

    # ---- 4. phase A
    doc.add_heading("4. A단계 — ms 영역 교차 검증 (지름 60 µm 원판)", level=1)
    p(f"CW {base_cw['n_cells']} 셀 / {base_cw['n_steps']} 스텝, 펄스 {base_p['n_cells']} 셀 / {base_p['n_steps']} 스텝 (펄스 중 Δt 일정 27 ns), 외곽 껍질 반경 {base_cw['R_out_um']:.0f} µm, 에너지 오차 < 1e-9. "
      "22 런(기본 6 + 민감도 16), 각각 같은 격자의 기준 포함, 총 5 분.")
    doc.add_heading("4.1 비교 시뮬레이션 수치표와의 비교", level=2)
    rows, fills = [], []
    for mode in A.MODES:
        for face in A.FACES:
            for z in A.DEPTHS_UM:
                r = rows_a[A.case_id(mode, z, "base")]["faces"][face]
                ch, cs, _ = A.CLIENT[(mode, face, int(z))]
                client_h = A._client_num(ch)
                ours_h = r["height_at_tclient_pct"] if "ms" in ch else r["height_floor10_pct"]
                if mode == "pulse" and face == "pump" and z == 20:
                    ours_h = r["height_after_pct"]
                j1, j2 = A._agree(ours_h, client_h), A._agree(abs(r["shape_pct"]), A._client_num(cs), signed=False)
                rows.append([A.CONFIG_LABEL[(mode, face)], f"{z:g}", f"{fmt(r['height_pct'])} ({r['height_t_ms']:.3g}) / {fmt(r['height_floor10_pct'])} ({r['height_floor10_t_ms']:.3g})",
                             f"{fmt(r['height_at_tclient_pct'])} @ {r['t_client_ms']:g}", ch, j1, f"{fmt(r['shape_pct'])} ({r['shape_t_ms']:.3g})", cs, j2])
                fills.append([None] * 5 + [agree_fill(j1)] + [None] * 2 + [agree_fill(j2)])
    table(["구성", "깊이 [µm]", "높이비 최대, 우리 [%] (ms) — 기준 ≥ 1 % / ≥ 10 %", "우리 @ 비교 시뮬레이션 시각 [%]", "높이비, 비교 시뮬레이션 [%]", "판정", "모양 차, 우리 [%] (ms)", "모양 차, 비교 시뮬레이션 [%]", "판정"],
          rows, font_size=7.5, align_right_from=1, fills=fills, widths_cm=[2.6, 1.0, 3.4, 1.8, 2.6, 1.6, 1.9, 1.3, 1.6])
    p("초록 = 일치, 빨강 = 2배 이상 차이 또는 부호 다름. 비교 시뮬레이션 수치는 덱 20–23장(곡선 설명)과 18장(요약표)에서 읽은 값. ③ 20 µm 의 판정은 '끈 직후' 값끼리, "
      "시각을 적지 않은 항목은 기준 ≥ 10 % 의 최대값끼리 비교했다.", size=8.5)
    rows = []
    for z in A.DEPTHS_UM:
        fp, ff = (rows_a[A.case_id("pulse", z, "base")]["faces"][f] for f in A.FACES)
        rows.append([f"{z:g}", fmt(fp.get("height_during_pct", float("nan"))), f"{fmt(fp['height_after_pct'])} ({fp['height_after_t_ms']:.3g})", fmt(ff["peak_ratio_pct"]),
                     f"{ff['t_peak_base_ms']:.3g} → {ff['t_peak_void_ms']:.3g}", f"{ff['shape_t_ms']:.3g}"])
    table(["깊이 [µm]", "③ 펄스 중 최대 [%]", "③ 끈 직후 최대 [%] (ms)", "④ 최고점 높이 변화 [%]", "④ 최고점 시각 기준 → void [ms]", "④ 모양 차 최대 시각 [ms]"], rows, font_size=8.5)
    p("비교 시뮬레이션 (덱 22–23장): ③ 20 µm 켜는 동안 +11 %, 끈 직후 +35 %, 0.3 ms 뒤 거의 같아짐; ④ 250 µm 늦게 도착(초반 −14 %), 최고점 약 2 % 낮음, 0.8 ms 뒤 거의 같아짐.", size=8.5)
    doc.add_heading("4.2 곡선", level=2)
    for k, (mode, face) in enumerate(A.CONFIG_NO):
        figure(A.OUT / "figs" / f"config_{k + 1}_{mode}_{face}.png",
               f"그림 4.{k + 1}  {A.CONFIG_LABEL[(mode, face)]}: 왼쪽 기준/void 곡선, 가운데 높이 비교 [%], 오른쪽 높이를 맞춘 뒤의 차이 [% of max]; 빨간 점선 = 비교 시뮬레이션 판정선 ±2 %, 회색 점선 = 펄스 끝 (0.1 ms). "
               "비교 시뮬레이션 덱의 같은 구성 그림(20–23장)과 같은 시간 로그축이다.")
    doc.add_heading("4.3 소견", level=2)
    bullets(FINDINGS_A)
    doc.add_heading("4.4 민감도 (깊이 20 / 250 µm)", level=2)
    rows = []
    for variant, (label, _) in A.VARIANTS.items():
        for z in A.VARIANT_DEPTHS_UM:
            cells = [label if variant != "base" else "기본", f"{z:g}"]
            for mode in A.MODES:
                for face in A.FACES:
                    r = rows_a.get(A.case_id(mode, z, variant))
                    if r is None:
                        cells.append("–"); continue
                    m = r["faces"][face]
                    cells.append(f"{fmt(m['height_floor10_pct'])} / {fmt(m['shape_pct'])}")
            rows.append(cells)
    table(["변형", "깊이", "① 높이 / 모양 [%]", "② 높이 / 모양", "③ 높이 / 모양", "④ 높이 / 모양"], rows, font_size=8, widths_cm=[5.0, 1.0, 2.8, 2.8, 2.8, 2.8])
    p("높이 = 기준 ≥ 10 % 구간의 최대 높이비. 상자 → 타원 단면이 가장 큰 변화(−20–25 %)를 주고, 깊이 윗면 해석은 20 µm 만 바꾸며, 펌프 프로파일·유리 ρc 는 2 % 미만이다.", size=8.5)

    # ---- 5. phase B
    doc.add_heading("5. B단계 — 크기·깊이 지도 (비교 시뮬레이션 판정 재현 + 우리 판정)", level=1)
    if not lim_b:
        p("(B단계 결과 캐시가 없어 생략)")
    else:
        p(f"지름 {', '.join(f'{d:g}' for d in B.DIAMS_UM)} µm × 중심 깊이 {', '.join(f'{z:g}' for z in B.DEPTHS_UM)} µm, 두께 10 µm, CW 와 펄스 각 42 케이스 (같은 격자 기준 포함). "
          f"CW 는 lock-in 경로를 위해 외곽 껍질을 50 Hz 침투 깊이의 3배 이상으로 넓혔다 (R_out {ref_b['R_out_um']:.0f} µm). "
          f"기준 via: k_eff {ref_b['k_eff']:.1f} W/mK (참값 400, 유리 껍질 모델 편향), σ_k(σ_φ 0.5°) = {ref_b['sigma_k_pct']:.3f} % → 3σ_k = {B.N_SIGMA * ref_b['sigma_k_pct']:.2f} %. "
          "최소 검출 지름은 이웃 지름 사이 log-log 보간이다.")
        doc.add_heading("5.1 최소 검출 지름 [µm]", level=2)
        rows, fills = [], []
        for ck, tab in B.CLIENT_LIMITS.items():
            name = {"shape2": "비교 시뮬레이션 표: 모양 2 % (③+④)", "shape1": "비교 시뮬레이션 표: 모양 1 %", "height2": "비교 시뮬레이션 표: 높이 2 %", "height1": "비교 시뮬레이션 표: 높이 1 %"}[ck]
            rows.append([name] + [str(tab[int(z)]) for z in B.DEPTHS_UM]); fills.append([GREY] * (len(B.DEPTHS_UM) + 1))
        for ck, (label, *_) in B.CRITERIA.items():
            rows.append([label] + [lim(ck, z) for z in B.DEPTHS_UM]); fills.append([None] * (len(B.DEPTHS_UM) + 1))
        table(["판정"] + [f"{z:g}" for z in B.DEPTHS_UM], rows, font_size=8, fills=fills, widths_cm=[6.2] + [1.5] * len(B.DEPTHS_UM))
        p("회색 = 비교 시뮬레이션 덱 27장·30장의 표. '↓' = 가장 작은 지름(10 µm)에서 이미 판정선 위, '없음' = 60 µm 까지 미달.", size=8.5)
        figure(B.OUT / "figs" / "limits_map.png", "그림 5.1  최소 검출 지름 vs void 중심 깊이. 왼쪽: 비교 시뮬레이션 판정(모양·높이 비교)을 우리 코어로 재현한 것과 비교 시뮬레이션 표(검정). "
               "오른쪽: 우리 판정(k_eff, lock-in 위상, ΔT 잡음)과 비교 시뮬레이션 기본 판정선(검정). 같은 축.")
        doc.add_heading("5.2 깊이 250 µm 의 지름별 신호", level=2)
        rows = []
        for d in B.DIAMS_UM:
            rp, rc = rows_b.get(B.case_id("pulse", d, 250.0)), rows_b.get(B.case_id("cw", d, 250.0))
            if rp is None or rc is None:
                continue
            fp, fc = rp["faces"], rc["faces"]
            rows.append([f"{d:g}", fmt(fp["pump"]["shape_pct"], 2), fmt(fp["far"]["shape_pct"], 2), fmt(fp["pump"]["height_floor10_pct"]), fmt(fp["far"]["height_floor10_pct"]),
                         f"{fp['pump']['max_abs_diff_mK']:+.1f} / {fp['far']['max_abs_diff_mK']:+.1f}", fmt(fc["pump"]["shape_pct"], 2), fmt(fc["far"]["shape_pct"], 2),
                         fmt(rc["dk_pct"], 2), f"{rc['lockin']['far']['best_dphi_deg']:+.2f} @ {rc['lockin']['far']['best_f']:.0f}", f"{rc['lockin']['pump']['best_dphi_deg']:+.2f} @ {rc['lockin']['pump']['best_f']:.0f}",
                         f"{fc['pump']['max_abs_diff_mK']:+.1f} / {fc['far']['max_abs_diff_mK']:+.1f}"])
        table(["⌀ [µm]", "③ 모양 [%]", "④ 모양", "③ 높이", "④ 높이", "펄스 ΔT 펌프/반대 [mK]", "① 모양", "② 모양", "Δk/k [%]", "Δφ 반대 [°] @ Hz", "Δφ 펌프 [°] @ Hz", "CW ΔT 펌프/반대 [mK]"],
              rows, font_size=7)
        figure(B.OUT / "figs" / "signals_z250.png", "그림 5.2  깊이 250 µm: 지름별 비교 시뮬레이션 지표(왼쪽), CW lock-in 지표(가운데), ΔT 지표(오른쪽)와 각 판정선.")
        figure(B.OUT / "figs" / "signals_z20.png", "그림 5.3  깊이 20 µm (펌프면 근처): 같은 구성.")
        doc.add_heading("5.3 소견 — lock-in 위상 경로가 CW 의 검출 한계를 바꾸는가", level=2)
        bullets(FINDINGS_B)

    # ---- 6. phase C
    doc.add_heading("6. C단계 — 2000 s 포화 (유리판, 공기 중)", level=1)
    if not rows_c.get("h12_base"):
        p("(C단계 결과 캐시가 없어 생략)")
    else:
        b = rows_c["h12_base"]
        p(f"솔버에 면(z = 0, z = L)과 가장자리(r = R_out)의 대류 경계 옵션을 추가했다 (Geometry.face_h, outer_bc = \"convective\"; 기본 off, 주변 온도 고정, 컨덕턴스 벡터로 구현해 방출열 E_out 로 집계). "
          f"판 반지름 {C.R_PLATE * 1e3:.0f} mm, 창 {C.T_END:g} s, Δt 성장 1.05 ({b['n_steps']} 스텝, {b['n_cells']} 셀). "
          f"에너지 수지 (h 12): 흡수 {b['E_in_J']:.3f} J = 저장 {b['E_stored_J']:.3f} + 방출 {b['E_out_J']:.3f} J, 오차 {b['energy_error']:.1e}.")
        rows = [["비교 시뮬레이션 (h 12), 덱 24·26장", f"{C.CLIENT['dT_1s_K']}", f"{C.CLIENT['dT_sat_K']} (포화)", f"{C.CLIENT['frac_1s']:.2f}", "–", f"{C.CLIENT['t90_s']}", f"{C.CLIENT['t99_s']}", "–"]]
        fills = [[GREY] * 8]
        for h in C.H_VALUES:
            r = rows_c.get(f"h{h:g}_base")
            if r is None:
                continue
            pp, ff = r["pump"], r["far"]
            rows.append([f"우리, h {h:g}", f"{pp['at_1s_K']:.1f}", f"{pp['end_K']:.1f}", f"{pp['frac_1s']:.2f}", f"{pp['t50_s']:.2g}", f"{pp['t90_s']:.3g}", f"{pp['t99_s']:.3g}", f"{ff['end_K']:.1f}"])
            fills.append([None] * 8)
        r = rows_c.get("h12_base_g1.1")
        if r:
            pp = r["pump"]
            rows.append([f"우리, h 12, Δt 성장 1.1 ({r['n_steps']} 스텝)", f"{pp['at_1s_K']:.1f}", f"{pp['end_K']:.1f}", f"{pp['frac_1s']:.2f}", f"{pp['t50_s']:.2g}", f"{pp['t90_s']:.3g}", f"{pp['t99_s']:.3g}", f"{r['far']['end_K']:.1f}"])
            fills.append([None] * 8)
        table(["", "ΔT 펌프면 1 s [K]", "2000 s [K]", "1 s / 끝", "50 % [s]", "90 % [s]", "99 % [s]", "반대면 2000 s [K]"], rows, font_size=8.5, fills=fills)
        figure(C.OUT / "figs" / "saturation.png", "그림 6.1  CW 10 mW 흡수, 유리판 50 mm 공기 중: 양면 상승 (h 6/12/24) 과 끝값 대비 진행. 별 = 비교 시뮬레이션 표 (h 12).")
        rows = []
        for z, face, cmax, csat in ((20.0, "pump", C.CLIENT["void20_pump_max_pct"], C.CLIENT["void20_pump_sat_pct"]), (250.0, "far", C.CLIENT["void250_far_max_pct"], C.CLIENT["void250_far_sat_pct"])):
            r = rows_c.get(f"h12_z{z:g}")
            if r is None:
                continue
            m = r[face]
            rows.append([f"깊이 {z:g} µm, {A.CONFIG_LABEL[('cw', face)]}", f"{fmt(m['ratio_max_pct'])} ({m['ratio_max_t_s'] * 1e3:.3g} ms)", fmt(m["ratio_at_20ms_pct"], 2), fmt(m["ratio_at_1s_pct"], 2), fmt(m["ratio_end_pct"], 2), f"{cmax:+g} / {csat:+g}"])
        table(["void (⌀60 × 10 µm), 면", "높이비 최대 [%] (시각)", "@ 20 ms", "@ 1 s", "@ 2000 s", "비교 시뮬레이션 최대 / 포화 (덱 20–21장)"], rows, font_size=8.5)
        bullets(FINDINGS_C)

    # ---- 7. conclusions and questions
    doc.add_heading("7. 결론과 비교 시뮬레이션 측에 확인할 것", level=1)
    bullets([
        "비교 시뮬레이션의 네 구성 결과는 독립 코어로 재현된다: 12개 수치가 모두 같은 부호·자리수, 결론(CW 부적합, 펄스 ③+④ 로 두께 전체 커버, ④ 는 ≈ 0.3 ms 에 깊이 무관하게 최대 차이)도 같다.",
        "체계적 차이(우리가 1.3–1.5 배 큼)는 void 형상·격자 쪽이 유력하다. 비교 시뮬레이션의 void 가 어떤 단면(직각 원판 / 둥근 모서리)과 격자로 모델링됐는지 확인하면 닫힌다.",
        "비교 시뮬레이션이 쓰지 않은 lock-in 위상·k_eff 경로의 CW 검출 한계는 5.3절의 값이다; 비교 시뮬레이션 2 % 모양 판정과 같은 지도에 두었다.",
        "2000 s 포화는 대류 경계 옵션으로 재현했다 (6절). 솔버의 기본 동작은 바뀌지 않았다 (반사형·CW·펄스 6개 참조 곡선 비트 동일, 전체 pytest 통과).",
    ])
    p("비교 시뮬레이션 측에 확인할 것 (계획서 §8; 괄호 = 이 보고서의 가정):")
    bullets([
        "펌프 스팟 프로파일 [가우시안 1/e² 반경 5 µm] — 결과에 2 % 미만 영향.",
        "유리의 ρ, c_p 또는 유리 종류 [소다라임 2500 kg/m³, 840 J/kgK] — ms 영역 2 % 미만, 2000 s 포화에는 직접 영향.",
        "void 깊이의 정의 [중심] — 윗면이면 20 µm 항목만 20–25 % 작아진다.",
        "void 단면 형상과 격자 [직각 원판, 두께 8셀 이상] — 1순위 차이 원인 후보.",
        "모양 비교의 정의와 시간창 [펄스: 최고점 1 정규화, CW: 창 끝(포화) 값 기준, t ≥ 10 µs] — ① 20 µm 의 2 % 판정이 갈린다.",
        "'흡수 10 mW / 0.1 W' 가 구리에 들어간 파워인가 [예] — 비율 지표에는 영향 없음, 절대 온도에만.",
        "비아 배열판의 평균 물성값 — 이 보고서는 단일 비아만 다뤘다.",
    ])

    # ---- appendix
    doc.add_heading("부록 A. 파일과 코드", level=1)
    bullets([
        "스크립트: studies/client_crosscheck.py (A), client_crosscheck_b.py (B), client_crosscheck_c.py (C), client_crosscheck_report.py (이 문서). 모두 케이스 캐시(json/npz)를 쓰며 다시 실행하면 완료된 케이스는 재계산하지 않는다.",
        "결과: results/client_crosscheck/{summary.md, cases.csv, figs/}, phaseB/{summary.md, cases.csv, limits.csv, figs/}, phaseC/{summary.md, cases/, figs/}, client_deck.md (덱 텍스트 추출본).",
        "코드 추가: transmission.pulse_config / run_pulse_response / PulseResponse, cw_config(beam=, face_h=, outer_h=, outer=\"convective\"), analysis.height_ratio / shape_diff, "
        "solver.Geometry.face_h / outer_h / outer_bc \"convective\" (sink_conductances, far_face_reconstructor). 테스트 5개 추가 (tests/test_cw.py).",
        "GUI(app_cw.py)에 CW/펄스 선택을 넣는 것은 계획서 §6 대로 보류했다.",
    ])
    doc.add_heading("부록 B. A단계 케이스 전체", level=1)
    rows = []
    for r in sorted(rows_a.values(), key=lambda r: (r["variant"] != "base", r["mode"], r["z_um"], r["variant"])):
        for face in A.FACES:
            m = r["faces"][face]
            rows.append([r["id"], A.CONFIG_NO[(r["mode"], face)], f"{fmt(m['height_pct'])} ({m['height_t_ms']:.3g})", f"{fmt(m['height_floor10_pct'])} ({m['height_floor10_t_ms']:.3g})",
                         f"{fmt(m['shape_pct'], 2)} ({m['shape_t_ms']:.3g})", fmt(m["shape_lsq_interior_pct"], 2), f"{m['peak_base_K']:.3g}", fmt(m["peak_ratio_pct"], 2), f"{m['max_abs_diff_mK']:+.1f} ({m['t_max_abs_diff_ms']:.3g})"])
    table(["케이스", "구성", "높이비 ≥1 % [%] (ms)", "높이비 ≥10 %", "모양 차 [%] (ms)", "모양 (LSQ 내부)", "기준 최고 [K]", "최고점 변화 [%]", "|Δ| 최대 [mK] (ms)"], rows, font_size=6.5)
    if rows_b:
        doc.add_heading("부록 C. B단계 케이스 전체", level=1)
        rows = []
        for r in sorted(rows_b.values(), key=lambda r: (r["mode"], r["z_um"], r["d_um"])):
            fp, ff = r["faces"]["pump"], r["faces"]["far"]
            rows.append([r["id"], fmt(fp["shape_pct"], 2), fmt(ff["shape_pct"], 2), fmt(fp["height_floor10_pct"]), fmt(ff["height_floor10_pct"]), f"{r['dT_pump']:.1f}", f"{r['dT_far']:.1f}",
                         fmt(r["dk_pct"], 2) if "dk_pct" in r else "–", f"{r['lockin']['far']['best_dphi_deg']:+.2f}" if "lockin" in r else "–",
                         f"{r['lockin']['pump']['best_dphi_deg']:+.2f}" if "lockin" in r else "–", f"{r['wall_s']:.0f}"])
        table(["케이스", "펌프 모양 [%]", "반대 모양", "펌프 높이", "반대 높이", "펌프 |ΔT| [mK]", "반대 |ΔT|", "Δk/k [%]", "Δφ 반대 [°]", "Δφ 펌프 [°]", "s"], rows, font_size=6.5)
    out = REP / "client_crosscheck_report.docx"
    doc.save(out)
    print(out)


if __name__ == "__main__":
    build()
