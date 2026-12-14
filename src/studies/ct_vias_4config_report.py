"""Word report of the CT-via study under the four transmission configurations (studies/ct_vias_4config.py).
Reads the caches only (results/ct_vias_4config/cases, calibration.json) and never starts a solve.

Output: results/ct_vias_4config/report/ct_vias_4config_report.docx
Run from src:   .venv\\Scripts\\python.exe studies\\ct_vias_4config_report.py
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
import ct_vias_4config as S  # noqa: E402

REP = S.OUT / "report"
FONT = "Malgun Gothic"
PREV_REPORT = "『TGV CT via 시뮬레이션 결과 보고』 (results/ct_vias, 2026-10-29, 반사형 27.6 µs 펄스, 81 비아)"

rows = []
for p in S.via_files():
    jp = S.CASES_DIR / f"{S.via_id(p)}.json"
    if jp.exists():
        rows.append(json.loads(jp.read_text(encoding="utf-8")))
rows.sort(key=lambda r: S.SELECTED.index(r["id"]) if r["id"] in S.SELECTED else 999)
cal = json.loads((S.OUT / "calibration.json").read_text(encoding="utf-8")) if (S.OUT / "calibration.json").exists() else {}
vias_all = {}
p_all = S.SRC / "results" / "ct_vias" / "summary" / "vias.csv"
if p_all.exists():
    import csv
    vias_all = {r["id"]: r for r in csv.DictReader(open(p_all, encoding="utf-8-sig"))}


def m(r, mode, face, kind="void"):
    return r["modes"][mode]["faces"][face][kind]


def detected(r, kind="void", line=2.0):
    return [A.CONFIG_NO[(mo, fc)] for mo in A.MODES for fc in A.FACES if abs(m(r, mo, fc, kind)["shape_pct"]) >= line]


# ----------------------------------------------------------------------------- findings (edited after reading the numbers)
FINDINGS: list[str] = []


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
TEXT_W = 17.0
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
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    tcpr.append(shd)


def table(header, body, font_size=9.0, align_right_from=1, fills=None, widths_cm=None):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(header):
        c = t.rows[0].cells[j]
        c.text = ""
        r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(font_size)
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        shade(c, "E6ECF4")
    for i, row in enumerate(body):
        cells = t.add_row().cells
        for j, v in enumerate(row):
            cells[j].text = ""
            r = cells[j].paragraphs[0].add_run(str(v)); r.font.size = Pt(font_size)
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


GREEN, GREY = "DDF0DD", "F2F2F2"


# ----------------------------------------------------------------------------- report
def build():
    REP.mkdir(parents=True, exist_ok=True)
    today = time.strftime("%Y-%m-%d")
    n_det = [r for r in rows if detected(r)]
    doc.add_paragraph("CT 촬영 비아의 TTR(CW·펄스) Void 검출 시뮬레이션 결과", style="Title")
    p("실제 TGV 비아의 CT 복셀 형상을 네 가지 측정 구성(CW / 100 µs 펄스 × 같은 면 / 반대 면)에 적용한 결과, 비교 시뮬레이션과 같은 조건·같은 판정", size=11, color=(0x44, 0x44, 0x44))
    p(f"작성 {today} · ns-TTR Simulator (3-D 복셀 코어) · 스크립트 studies/ct_vias_4config.py · CT 데이터 'CT 데이터 - voxels_ml_cu_r1' (81 비아, 2 시료)", size=9, color=(0x66, 0x66, 0x66))

    doc.add_heading("0. 요약", level=1)
    bullets(FINDINGS[:4] if FINDINGS else [f"{len(rows)}개 비아 계산 완료, 모양 비교 2 % 로 검출되는 비아 {len(n_det)}개."])

    doc.add_heading("1. 데이터와 선정", level=1)
    p("CT 분할 결과 81개 비아(시료 144619, 173419; 라벨 0 유리 / 1 구리 / 2 void; 복셀 0.7–1.25 µm (z) × 1.4–1.5 µm (x, y); 펌프면 = CT 의 마지막 슬라이스)를 "
      f"반사형 조건으로 모두 계산한 앞선 보고 {PREV_REPORT} 에서는 void 가 펌프면에 닿은 3개 비아만 검출되었다. 이 보고는 네 구성 모두를 3-D 로 계산해야 하므로 (비아당 4 런, "
      "20–60 분) 아래 10개를 대표로 골랐다: void 없음 1, 펌프면 접촉 void 3 (앞선 보고의 검출 3개), 큰 매몰 void 2, 중간 깊이 2, 반대면 쪽 2. 나머지 비아는 같은 스크립트로 "
      "이어서 계산할 수 있다 (`--all`).")
    body = []
    for r in rows:
        va = vias_all.get(r["id"], {})
        body.append([r["id"], r["group"], f"{r['n_components']}", f"{r['void_fraction_pct']:.3f}", f"{r['largest_eq_diam_um']:.1f}", f"{r['largest_depth_um']:.0f}",
                     f"{r['largest_r_center_um']:.0f}", "예" if r["any_touches_pump_face"] else "–", "예" if r["any_touches_far_face"] else "–",
                     f"{r['wall_radius_um']['min']:.1f}–{r['wall_radius_um']['max']:.1f}"])
    table(["via", "그룹", "void 수", "부피비 [%]", "최대 void ⌀ [µm]", "중심 z [µm]", "축 거리 [µm]", "펌프면 접촉", "반대면 접촉", "벽 반경 [µm]"], body, font_size=8)

    doc.add_heading("2. 조건과 수치", level=1)
    bullets([
        "측정 조건 = 비교 시뮬레이션 조건 (A단계): 구리 k 400 W/mK, 유리 k 1.1 (소다라임 ρ 2500 / c_p 840), 가우시안 펌프 1/e² 5 µm, 프로브 4 µm 양면, "
        "흡수 CW 10 mW / 펄스 0.1 W × 100 µs, 관측창 20 ms, 양면 단열 + 외곽 단열 껍질. void 충전 k 0.026 (공기).",
        "기하 = CT 복셀 그대로 (3-D, 셀마다 다수 복셀의 라벨): 실제 벽 단면(가늘어진 비원형)과 void 형상이 그대로 들어간다. 모델 반지름 = 최대 footprint + 1.5 µm, 벽 바깥은 유리.",
        "기준 두 가지: (a) 같은 via 의 void 를 구리로 채운 것 (같은 격자, 3-D) → void 신호; (b) 이상 원기둥 ⌀80 µm (2-D) → 실제 벽의 효과. 측정에서 void 없는 참조 via 와 비교하면 (a)+(b) 가 함께 보인다.",
        f"3-D 수치: Δz {S.DZ_3D * 1e6:g} µm (복셀 캡), 벽 띠 Δr 1 µm, void 당 8셀 (미지수 한도 안에서 자동 완화), 펄스 중 Fourier 수 {S.FO_PULSE:g} (2-D 의 0.5 대신, 스텝 3930 → 212). "
        "판정 지표는 A단계와 같다 (높이 비교: 기준 ≥ 10 % 구간의 최대, 모양 비교: 펄스 최고점 1 / CW 끝값 1 정규화 뒤 최대 차, 판정선 2 %).",
    ])
    if cal:
        doc.add_heading("2.1 3-D 수치의 보정 (2-D 검정, ⌀60 × 10 µm 원판)", level=2)
        body = []
        for k, v in cal.items():
            body.append([k.replace("_z", ", 깊이 ") + " µm", f"{v['n_steps']['ref']} → {v['n_steps']['coarse']}",
                         f"{v['pump']['height_floor10_pct']['ratio']:.2f}", f"{v['pump']['shape_pct']['ratio']:.2f}",
                         f"{v['pump'].get('height_after_pct', {}).get('ratio', float('nan')):.2f}" if "height_after_pct" in v["pump"] else "–",
                         f"{v['far']['height_floor10_pct']['ratio']:.2f}", f"{v['far']['shape_pct']['ratio']:.2f}", f"{v['far']['peak_base_K']['ratio']:.3f}"])
        table(["케이스", "스텝 수", "펌프면 높이비 ×", "펌프면 모양 ×", "③ 끈 직후 ×", "반대면 높이비 ×", "반대면 모양 ×", "반대면 최고 ×"], body, font_size=8.5)
        p("× = (3-D 수치) / (A단계 수치). CW 와 반대면은 그대로이고, 펌프면 바로 아래 void (깊이 20 µm) 의 펄스 지표만 11–17 % 낮게 나온다. 3-D 결과의 ③ 값은 그만큼 과소평가로 읽는다.", size=8.5)

    doc.add_heading("3. 결과", level=1)
    doc.add_heading("3.1 void 신호 (실제 via − void 를 채운 via), 구성별", level=2)
    body, fills = [], []
    for r in rows:
        cells = [r["id"], r["group"], f"{r['largest_eq_diam_um']:.0f} @ {r['largest_depth_um']:.0f}"]
        f = [None, None, None]
        for mo in A.MODES:
            for fc in A.FACES:
                v = m(r, mo, fc)
                cells.append(f"{fmt(v['shape_pct'], 2)} / {fmt(v['height_floor10_pct'])}")
                f.append(GREEN if abs(v["shape_pct"]) >= 2.0 else None)
        det = detected(r)
        cells.append("".join(det) if det else "–")
        f.append(GREEN if det else None)
        body.append(cells); fills.append(f)
    table(["via", "그룹", "최대 ⌀ @ z [µm]", "① 모양 / 높이 [%]", "② 모양 / 높이", "③ 모양 / 높이", "④ 모양 / 높이", "검출 (모양 ≥ 2 %)"], body, font_size=8, fills=fills,
          widths_cm=[2.3, 3.0, 1.8, 2.0, 2.0, 2.0, 2.0, 1.9])
    p("초록 = 모양 비교 2 % 이상. 높이 비교는 기준 신호가 창 최대의 10 % 이상인 구간의 최대 (반사율 보정이 있어야 쓸 수 있는 지표).", size=8.5)
    doc.add_heading("3.2 실제 벽의 효과 (void 를 채운 via − 이상 원기둥 ⌀80 µm)", level=2)
    body = []
    for r in rows:
        body.append([r["id"], f"{r['wall_radius_um']['min']:.1f}–{r['wall_radius_um']['max']:.1f} (평균 {r['wall_radius_um']['mean']:.1f})"]
                    + [f"{fmt(m(r, mo, fc, 'wall')['shape_pct'], 2)} / {fmt(m(r, mo, fc, 'wall')['height_floor10_pct'])}" for mo in A.MODES for fc in A.FACES])
    table(["via", "벽 반경 [µm]", "① 모양 / 높이 [%]", "② 모양 / 높이", "③ 모양 / 높이", "④ 모양 / 높이"], body, font_size=8)
    p("실제 비아의 구리 단면은 ⌀80 µm 보다 작고 가늘어진다 (평균 반경 36 µm). void 없는 참조 via 가 이상 원기둥이라면 이 차이가 void 신호에 더해진다. "
      "같은 시료의 이웃 via 를 참조로 쓰면 벽 효과의 대부분이 상쇄된다.", size=8.5)
    doc.add_heading("3.3 측정이 보게 될 전체 차이 (실제 via − 이상 원기둥)", level=2)
    body = []
    for r in rows:
        body.append([r["id"]] + [f"{fmt(m(r, mo, fc, 'total')['shape_pct'], 2)} / {fmt(m(r, mo, fc, 'total')['height_floor10_pct'])}" for mo in A.MODES for fc in A.FACES])
    table(["via", "① 모양 / 높이 [%]", "② 모양 / 높이", "③ 모양 / 높이", "④ 모양 / 높이"], body, font_size=8)
    doc.add_heading("3.4 곡선", level=2)
    for r in rows:
        fp = S.FIG_DIR / f"{r['id']}.png"
        if fp.exists():
            figure(fp, f"그림 {r['id']} ({r['group']}): 위 — 이상 원기둥(회색), void 채운 실제 via(검정), 실제 via(빨강)의 네 구성 곡선; 아래 — void 신호(빨강)와 벽 효과(검정)의 높이 비교 [%], 점선 ±2 %.")
    doc.add_heading("3.5 소견", level=2)
    bullets(FINDINGS if FINDINGS else ["(결과 확인 뒤 작성)"])

    doc.add_heading("4. 결론과 과제", level=1)
    bullets(FINDINGS[-3:] if len(FINDINGS) > 4 else ["(결과 확인 뒤 작성)"])
    bullets([
        "나머지 71개 비아: 같은 스크립트 `--all --workers 3` 로 이어서 계산 (비아당 20–60 분).",
        "펌프면 바로 아래 void 의 ③ 지표는 3-D 수치 보정표(2.1절)만큼 과소평가다; 필요하면 해당 비아만 Fo 를 낮춰 다시 계산한다.",
        "측정과 비교할 때 참조 via 는 같은 시료의 void 없는 이웃 via 로 잡아 벽 효과를 상쇄한다 (3.2절).",
    ])
    doc.add_heading("부록 A. 계산량", level=1)
    body = [[r["id"], f"{r['modes']['cw']['n_unknowns']:,}", f"{r['modes']['cw']['n_theta']}", f"{r['modes']['cw']['n_steps']}", f"{r['modes']['cw']['wall_s'] / 60:.0f}",
             f"{r['modes']['pulse']['n_unknowns']:,}", f"{r['modes']['pulse']['n_steps']}", f"{r['modes']['pulse']['wall_s'] / 60:.0f}", f"{r['modes']['cw']['energy_error']:.0e}"] for r in rows]
    table(["via", "CW 미지수", "θ 셀", "CW 스텝", "CW 분", "펄스 미지수", "펄스 스텝", "펄스 분", "에너지 오차"], body, font_size=8)
    out = REP / "ct_vias_4config_report.docx"
    doc.save(out)
    print(out)


if __name__ == "__main__":
    build()
