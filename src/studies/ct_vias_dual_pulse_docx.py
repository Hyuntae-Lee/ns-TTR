"""Word text of the dual-side pulsed CT-via report; called by ct_vias_dual_pulse_report.py --docx."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from ct_vias_dual_pulse import CASES_DIR, CONFIGS, CRITERIA, N_SIGMA, OUT
from ct_vias_dual_pulse_report import CFG_SHORT, EPS_R, FIG_DIR, KW, SIDE, TAU_TXT, TITLE, VIA_DIR, extra_analysis, fmt_r, keywords, load_all

FONT = "Malgun Gothic"
NAVY = RGBColor(0x1F, 0x3A, 0x5F)
RED, BLUE = RGBColor(0xC8, 0x10, 0x2E), RGBColor(0x2A, 0x6F, 0xB0)
SPOT_LIMIT = 0.01               # a detected cell whose pump or probe spot has less than this on non-copper is a thermal signal
RANGES = ["0–2", "2–5", "5–10", "10–20", "20–40", "40–100", "100–200", "200–400", "400–500"]
CRIT_NAME = {"default": "기본 (σ 1×10⁻⁶, 상대 3 %, 10 K)", "sigma1e-5": "σ 1×10⁻⁵", "sigma1e-7": "σ 1×10⁻⁷", "rel2pct": "상대 기준 2 %",
             "rel5pct": "상대 기준 5 %", "E1K": "에너지 기준 ΔT 1 K", "E50K": "에너지 기준 ΔT 50 K"}


class Doc:
    def __init__(self):
        d = self.d = Document()
        s = d.sections[0]
        s.page_width, s.page_height = Cm(21.0), Cm(29.7)
        s.left_margin = s.right_margin = Cm(2.0)
        s.top_margin = s.bottom_margin = Cm(2.0)
        st = d.styles["Normal"]
        st.font.name, st.font.size = FONT, Pt(10)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        for name in ("Heading 1", "Heading 2", "Heading 3", "Title"):
            hs = d.styles[name]
            hs.font.name = FONT
            hs.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
            hs.element.rPr.rFonts.set(qn("w:ascii"), FONT)
            hs.element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
            hs.font.color.rgb = NAVY
        self.footer(s)

    def footer(self, section):
        p = section.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self.field(p, "PAGE")

    @staticmethod
    def field(p, code):
        for kind, text in (("begin", None), (None, code), ("end", None)):
            r = p.add_run()
            if kind:
                e = OxmlElement("w:fldChar")
                e.set(qn("w:fldCharType"), kind)
            else:
                e = OxmlElement("w:instrText")
                e.set(qn("xml:space"), "preserve")
                e.text = text
            r._r.append(e)

    def P(self, text, bold=False, italic=False, size=None, align=None, style=None, after=None):
        p = self.d.add_paragraph(style=style)
        r = p.add_run(text)
        r.bold, r.italic = bold, italic
        if size:
            r.font.size = Pt(size)
        if align == "c":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if after is not None:
            p.paragraph_format.space_after = Pt(after)
        return p

    def H(self, text, level):
        return self.d.add_heading(text, level)

    def B(self, text):
        return self.P(text, style="List Bullet")

    def table(self, header, data, widths=None, size=8.0, shade=None, gap=True):
        t = self.d.add_table(rows=1, cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        for i, h in enumerate(header):
            self.cell(t.rows[0].cells[i], h, size, bold=True, fill="DCE6F1")
        trp = t.rows[0]._tr.get_or_add_trPr()
        e = OxmlElement("w:tblHeader")
        e.set(qn("w:val"), "true")
        trp.append(e)
        for ri, row in enumerate(data):
            cells = t.add_row().cells
            for i, v in enumerate(row):
                f = shade(ri, i) if shade else None
                self.cell(cells[i], v, size, fill=f)
        if widths:
            for row in t.rows:
                for i, w in enumerate(widths):
                    row.cells[i].width = Cm(w)
        if gap:
            self.d.add_paragraph().paragraph_format.space_after = Pt(2)
        return t

    @staticmethod
    def cell(c, text, size, bold=False, color=None, fill=None):
        c.text = ""
        p = c.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        r = p.add_run(str(text))
        r.font.size = Pt(size)
        r.bold = bold
        if color is not None:
            r.font.color.rgb = color
        if fill:
            s = OxmlElement("w:shd")
            s.set(qn("w:val"), "clear")
            s.set(qn("w:color"), "auto")
            s.set(qn("w:fill"), fill)
            c._tc.get_or_add_tcPr().append(s)

    def fig(self, path, caption, width_cm=16.5):
        self.d.add_picture(str(path), width=Cm(width_cm))
        self.d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        if caption:
            self.P(caption, italic=True, size=9, align="c")

    def section(self, landscape):
        s = self.d.add_section(WD_SECTION.NEW_PAGE)
        w, h = Cm(29.7), Cm(21.0)
        s.orientation = WD_ORIENT.LANDSCAPE if landscape else WD_ORIENT.PORTRAIT
        s.page_width, s.page_height = (w, h) if landscape else (h, w)
        m = Cm(1.3) if landscape else Cm(2.0)
        s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = m
        s.footer_distance = Cm(0.5) if landscape else Cm(1.25)
        return s


def e(x, n=2):
    """1.5e-03 -> 1.5×10⁻³"""
    if x == 0:
        return "0"
    p = int(np.floor(np.log10(abs(x))))
    sup = str(p).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{x / 10 ** p:.{n}g}×10{sup}"


def signal_groups(x, sp, name):
    """via -> '열 흐름' if a detected cell has both spots on copper, '표면 개구' if every detected cell has a spot on an open void."""
    probe_side = {"a": "top", "b": "bottom", "c": "bottom", "d": "top"}
    hits = x[x[f"detect_{name}"]]
    cov = [max(sp.loc[i, f"{SIDE[k]}_pump_void"], sp.loc[i, f"{probe_side[k]}_probe_void"]) for i, k in zip(hits.id, hits.config)]
    low = hits.assign(cov=cov).groupby("id")["cov"].min()
    return {i: ("열 흐름" if m < SPOT_LIMIT else "표면 개구") for i, m in low.items()}


def build():
    v, c, s, vc = load_all()
    kw = {i: keywords(i, s, vc) for i in s.index}
    sp, x, sf = extra_analysis(c)
    runs = {cid: json.loads((CASES_DIR / f"{cid}.json").read_text(encoding="utf-8")) for cid in v.index}
    det = list(v[v.detect_default].sort_values("max_abs_r", ascending=False).index)
    ranked = list(v.sort_values("max_abs_r", ascending=False).index)
    det_norm = sorted(x[x.det_norm].id.unique())
    old = pd.read_csv(OUT.parent / "ct_vias" / "cases.csv")
    old_det = list(old[old.detectable].id)
    new_only = [i for i in det if i not in old_det]
    grp = signal_groups(x, sp, "default")
    g_open = [i for i in det if grp[i] == "표면 개구"]
    g_heat = [i for i in det if grp[i] == "열 흐름"]
    no_void = (s.n_components == 0).sum()
    D = Doc()
    P, H, B, table, fig = D.P, D.H, D.B, D.table, D.fig

    D.d.add_heading(TITLE, 0)
    P("CT 로 촬영한 구리 via 81 개를 양면 펌프·프로브 4 구성 × 펄스폭 9 종으로 계산한 void 검출 평가", size=10, align="c")
    P("작성 2026-11-05 · 계획서 docs/ct-vias-dual-side-pulse-plan.md · 결과 src/results/ct_vias_dual_pulse/", size=9, align="c")
    P("표기: (내 계산) = 이 보고서를 쓰며 따로 계산한 값, (가정) = 근거 자료 없이 둔 값, (내 해석) = 계산 결과를 보고 내린 해석.", size=9, align="c")
    P("차례", bold=True, size=13)
    p = D.d.add_paragraph()
    D.field(p, 'TOC \\o "1-2" \\h \\z \\u')

    # --------------------------------------------------------------------- key results
    D.d.add_page_break()
    H("핵심 결과", 1)
    B("81 개 via 전체 계산이 끝났고 실패·재시도는 없다. 계산 방법 검증 4 종을 모두 통과했다. 계단 차분과 직접 펄스의 피크 차이는 2-D 시험에서 0.30 % 이내다(§4).")
    B(f"기본 기준으로 {len(det)} / 81 개가 검출된다: {', '.join(det)}. 민감도는 상대 기준 2 % 에서 {int(v.detect_rel2pct.sum())} 개, 5 % 에서 {int(v.detect_rel5pct.sum())} 개이고, "
      "σ(1×10⁻⁵, 1×10⁻⁷)와 에너지 기준(1 K, 50 K)을 바꿔도 9 개로 같다. 즉 검출 수를 정하는 것은 상대 기준이다.")
    B(f"최대 비율은 {ranked[0]} 의 {100 * v.max_r[ranked[0]]:.1f} % (구성 {v.max_r_config[ranked[0]]}, τ {TAU_TXT[int(v.max_r_k[ranked[0]])]}) 다.")
    B("검출 9 개 가운데 8 개는 표면에 열린 void 가 신호를 만들고, 나머지 1 개(173419_r6c3)는 상단 5 µm 아래의 ⌀27 µm 큰 void 가 만든다. 모든 void 가 내부 void(양면에서 15 µm 보다 깊음)인 via 는 하나도 검출되지 않는다. 다만 15 µm 는 검출 한계가 아니다(§9.4).")
    B(f"상단 펌프 한 면만 쓰던 이전 연구의 검출 {len(old_det)} 개({', '.join(old_det)})는 이번에도 모두 검출된다. 새로 검출된 {len(new_only)} 개({', '.join(new_only)})는 모두 하단 쪽 void 다. 다만 두 연구는 조건이 달라 숫자를 곧바로 비교할 수는 없다(§10).")
    B(f"검출 9 개는 성격이 둘로 나뉜다. 표면 개구 신호 {len(g_open)} 개({', '.join(g_open)}): 펌프나 프로브 스팟이 표면에 열린 void 에 직접 걸린 경우. 열 흐름 신호 {len(g_heat)} 개({', '.join(g_heat)}): 스팟은 구리 위에 있고 근처 void 가 열 흐름을 바꾼 경우. 판정 수는 이 둘을 함께 적는다(§7.1).")
    B("투과 구성 d 의 큰 음의 비율(−69.6, −24.8, −20.0, −9.4 %)은 void 를 통과한 열의 변화가 아니라, 펌프 스팟이 표면 개구 void 에 가려져 흡수 에너지가 줄어든 효과다. r 은 가려진 비율과 거의 같고 펄스폭에 무관하다(§9.1).")
    B(f"이 흡수 효과를 빼고 다시 판정해도(내 계산) 검출 via 는 {len(det_norm)} 개로 유지되고, 구성은 사실상 반사(a, c)로 모인다(§9.3).")

    # --------------------------------------------------------------------- premises
    H("전제 조건과 결정 사항", 1)
    P("이 보고서의 숫자는 아래 전제 위에서 나왔다. 2026-11-05 검토에서 정한 내용이다.")
    table(["항목", "정한 내용", "의미·영향"], [
        ["표면 개구 void 판정", f"검출 수를 표면 개구 신호와 열 흐름 신호로 나눠 함께 적는다", f"스팟이 void 에 {100 * SPOT_LIMIT:.0f} % 이상 걸린 칸으로만 검출되면 표면 개구 신호, 스팟이 둘 다 구리 위인 검출 칸이 하나라도 있으면 열 흐름 신호. 144619_r3c7 (1.0 %), 173419_r3c4 (1.6 %) 는 문턱에 가까워 열 신호 성분도 함께 있다(내 해석)"],
        ["개구부 광학 모델", "현재 상태로 정함: 구리가 아닌 표면 셀은 펌프를 흡수하지 않고, 프로브는 그 셀의 온도까지 그대로 평균한다", "구멍 안 다중 반사·산란은 없다. 펌프 가림 효과는 극단값이고, 프로브가 void 를 덮는 via(173419_r2c4, 173419_r1c4, 144619_r2c2)의 반사 값은 측정과 다를 수 있다"],
        ["빔 정렬", "오차 없음: 펌프·프로브 모두 via 중심에 정렬", "표면 void 가 중심에서 수 µm 떨어진 via 는 실제 정렬에 따라 값이 크게 달라질 수 있으나, 이 보고서는 평가하지 않았다"],
        ["반사 구성 a, c 의 σ_ref", f"현행 유지: 계산값이 0 이므로 임계값은 상대 기준 3 % 그대로", f"via 마다 baseline 반사 피크를 10 K 로 맞추는 에너지 규칙이 via 간 편차를 지운 결과다. 같은 펄스 에너지로 비교한 편차로 바꾸면 임계값은 최대 {300 * sf.max():.1f} % 이고 검출 수는 같다(§6.1)"],
        ["상대 기준", "3 % 유지", f"실측으로 정한 값은 아니다(가정). 2 % 면 {int(v.detect_rel2pct.sum())} 개, 5 % 면 {int(v.detect_rel5pct.sum())} 개로 판정이 달라지므로 민감도를 §7.1 에 함께 적는다. 실측 재현성 자료가 생기면 다시 볼 값이다"],
        ["유리", "소다라임 k 1.1 W/m·K", "GJ 조건. 계획서 초안의 용융 실리카에서 확정 변경"],
        ["하단면", "단열", "받침대나 흡착척 접촉은 고려하지 않는다"],
        ["빔 크기", "프로브 4 µm, 펌프 5 µm 는 모두 가우시안 1/e² 반지름", "강도가 중심의 13.5 % 로 떨어지는 반지름이다. 지름이 아니다. 반치폭(FWHM)으로는 프로브 4.7 µm, 펌프 5.9 µm (내 계산)"],
        ["C_TR", "−1.5×10⁻⁴ /K 유지", "588 nm 값의 출처는 확인되지 않았다(가정). 비율 r 에는 영향이 없고 절대 기준에만 영향이 있다"],
        ["키워드", "현재 표현과 문턱값 유지", "완성 문서를 보며 다시 정리한다"],
    ], widths=[3.2, 6.0, 7.8], size=8)
    P("용어", bold=True, after=2)
    B("비율 r: (target 피크 − baseline 피크) / baseline 피크. void 때문에 신호가 몇 % 변했는가.")
    B("상대 기준: r 이 이 값 이상이어야 검출로 치는 문턱. 기본 3 % 다. 신호가 잡음보다 커도, 펌프 에너지 요동이나 via 간 차이 같은 재현성 오차보다 작으면 void 로 단정할 수 없어서 둔다. 절대 기준(잡음 3σ)과 둘 다 넘어야 검출이다(§6).")
    B("표면 개구 void: 상단이나 하단 면에 구멍처럼 열린 void.")
    B("표면 근처 void: 면에 닿지 않고 상단이나 하단 면에서 15 µm 이내에 있는 void.")
    B("내부 void: 상단과 하단 면 모두에서 15 µm 보다 깊은 void. 벽면에 붙은 void 도 여기 들어간다. 빔은 벽면에 닿지 않기 때문이다. 15 µm 는 용어를 나누려고 둔 값이고 검출 한계가 아니다(§9.4).")
    B("표면 개구 신호 / 열 흐름 신호: 검출된 신호의 성격. 스팟이 void 에 직접 걸렸으면 표면 개구 신호, 스팟은 구리 위에 있고 근처 void 가 열 흐름을 바꿨으면 열 흐름 신호다. void 의 위치 구분과는 별개다.")
    B("기본 기준: 잡음 조건(|Δ(ΔR/R)| ≥ 3σ, σ = 1×10⁻⁶)과 상대 기준(|r| ≥ max(3 %, 3σ_ref))을 함께 만족하는 판정. 펄스 에너지는 baseline 피크 10 K 축척.")
    B("가림 비율: 가우시안 스팟의 세기 중 구리가 아닌 표면에 떨어지는 비율.")

    # --------------------------------------------------------------------- 1
    H("1. 목적과 범위", 1)
    P("TGV 구리 via 의 CT 데이터 81 개를 시뮬레이터에 복셀 그대로 넣고, via 양면에서 펌프·프로브할 때 void 를 ΔR/R 로 찾을 수 있는지 평가한다. 대상별로 4 구성 × 9 펄스폭, 곧 36 조건을 계산해 void 가 없는 기준과 비교한다.")
    B("target: 측정 대상. CT 그대로의 via.")
    B("baseline: void 없는 기준. 같은 via 의 void 를 구리로 채운 것(같은 격자, VoxelMaterial.filled_copy). 실제 측정의 baseline 은 다른 양품 via 이므로 via 간 편차를 σ_ref 로 따로 반영한다(§6).")
    table(["요청 항목 (계획서 §7)", "보고서 위치"], [
        ["a) 펄스폭별 ΔR/R 그래프: baseline·target 한 그래프, 피크 비율 (target − baseline)/baseline 수치 표시", "부록 B (via 별 1 페이지, 36 칸)"],
        ["b) 9 펄스폭 중 비율 최댓값 강조", "부록 B: 행별 최댓값 파란 테두리·굵은 글자, via 최댓값 빨간 테두리·★. 전체는 §7"],
        ["c) 81 개 void 형태 이미지 (옆 단면)", "§8.3 갤러리, 부록 B 왼쪽 XZ·YZ 단면"],
        ["d) 81 개 특징 키워드", "§8, 부록 A, 부록 B 머리글"],
    ], widths=[10.5, 6.5], size=8.5)

    # --------------------------------------------------------------------- 2
    H("2. CT 데이터", 1)
    n1, n2 = sum(i.startswith("144619") for i in s.index), sum(i.startswith("173419") for i in s.index)
    table(["항목", "값"], [
        ["파일", f"CT 데이터 - voxels_ml_cu_r1/<sample>/<via>.npz, 81 via (144619: {n1} 개, 173419: {n2} 개)"],
        ["라벨", "0 유리, 1 구리, 2 void"],
        ["복셀", "xy 1.407 µm (일부 1.477 µm), z 0.695 µm (일부 1.253 µm), 길이 500 µm"],
        ["구리 벽", f"z 별 등가 반지름 최소 {s.wall_R_min_um.min():.1f} µm, 최대 {s.wall_R_max_um.max():.1f} µm. 상하 비대칭 테이퍼가 있음"],
        ["void", f"via 당 연결 성분 {int(s.n_components.min())}–{int(s.n_components.max())} 개 (중앙값 {s.n_components.median():.0f}), 부피비 중앙값 {s.void_fraction_pct.median():.3f} %, 최대 {s.void_fraction_pct.max():.2f} %, 최대 등가 지름 {s.largest_eq_diam_um.max():.1f} µm. void 없는 via {no_void} 개"],
        ["표면 접촉", f"연결 성분 판정으로 상단 면 접촉 {int(s.any_touches_top.sum())} 개, 하단 면 접촉 {int(s.any_touches_bottom.sum())} 개, 벽 접촉 {int(s.any_touches_wall.sum())} 개"],
    ], widths=[2.5, 14.5], size=8.5)

    # --------------------------------------------------------------------- 3
    H("3. 시뮬레이션 방법", 1)
    H("3.1 측정 구성", 2)
    P("상단 = 펄스 시뮬레이터 온도맵의 위쪽 = CT 마지막 슬라이스(z_CT = 500 µm 끝)다. 상단 펌프 실행 1 회로 a, b 를, 하단 펌프 실행 1 회로 c, d 를 얻는다.")
    table(["구성", "펌프", "프로브", "종류", "실행"], [
        ["a", "상단", "상단", "반사", "상단 펌프 (pump_at_end=True)"], ["b", "상단", "하단", "투과", "상단 펌프"],
        ["c", "하단", "하단", "반사", "하단 펌프 (pump_at_end=False)"], ["d", "하단", "상단", "투과", "하단 펌프"]], widths=[1.5, 2, 2, 2, 9.5], size=8.5)
    H("3.2 펄스폭", 2)
    P("시뮬레이터 프리셋(ttr_sim/presets.py DEPTH_PRESETS)을 그대로 쓴다. τp = 2·d²/D_th, D_th = 1.16×10⁻⁴ m²/s, 사각 펄스.")
    table(["깊이 범위 [µm]"] + RANGES, [["τp"] + TAU_TXT], widths=[2.6] + [1.6] * 9, size=8)
    H("3.3 조건", 2)
    table(["항목", "값", "근거"], [
        ["구리", "k 398 W/m·K, 시뮬레이터 기본 물성", "시뮬레이터 기본값"],
        ["유리", "소다라임 k 1.1 W/m·K, ρ 2500 kg/m³, cp 840 J/kg·K", "GJ 조건으로 확정 (2026-11-05)"],
        ["void", "공기 k 0.026 W/m·K", "시뮬레이터 기본값"],
        ["펌프", "532 nm 가우시안, 1/e² 반지름 5 µm, via 중심, R 0.60", "GJ 비교 조건 (2026-11-03 결정)"],
        ["프로브", "588 nm 가우시안, 1/e² 반지름 4 µm, via 중심", "GJ 조건 \"반경 4 µm\" 를 1/e² 반지름으로 사용"],
        ["C_TR", "−1.5×10⁻⁴ /K", "시뮬레이터 값. 588 nm 구리 문헌값을 찾지 못함 (가정). 비율 r 에는 영향 없음"],
        ["경계", "상·하단 면 모두 단열 (하단 스택 없음)", "양면 측정 전제, 단열로 확정 (2026-11-05)"],
        ["펄스 에너지", "펄스폭·펌프면마다 baseline 반사면 피크 ΔT = 10 K 가 되도록 선형 축척", "시뮬레이터 규칙 (detection_map). 10 K 는 선형 모델 유효 상한"],
    ], widths=[2.2, 8.0, 6.8], size=8)
    q = c[c.config == "a"].groupby("k")[["E_inc_J", "E_abs_J"]].median()
    q2 = c[c.config == "c"].groupby("k")[["E_inc_J"]].median()
    table(["τ"] + TAU_TXT, [["입사 에너지 [µJ] 상단"] + [f"{1e6 * q.E_inc_J[k]:.3g}" for k in range(9)], ["입사 에너지 [µJ] 하단"] + [f"{1e6 * q2.E_inc_J[k]:.3g}" for k in range(9)],
                            ["흡수 에너지 [µJ] 상단"] + [f"{1e6 * q.E_abs_J[k]:.3g}" for k in range(9)]], widths=[3.2] + [1.53] * 9, size=7.5)
    P("표: 81 via 중앙값 (내 계산). 10 K 규칙 때문에 τ 가 길수록 에너지가 크다.", size=8.5, italic=True)
    H("3.4 계단 응답으로 펄스 응답 구하기", 2)
    P("모델이 선형이므로 폭 τ 사각 펄스의 응답은 S(t) − S(t − τ) 다(S = 계단 응답). via 당 3-D 4 회(펌프면 2 × target/baseline)로 9 펄스폭을 모두 얻는다. 펄스폭마다 따로 돌리면 via 당 36 회가 필요해 81 개에 2–3 주가 걸린다.")
    H("3.5 시간·격자 설정", 2)
    table(["항목", "값", "근거"], [
        ["첫 시간 스텝", "1 ns (17.2 ns 펄스의 1/17)", "검증 §4.1"],
        ["시간 스텝 증가", "스텝당 10 % (8 스텝 블록), 0–10 ms 에 148 스텝", "5 %·3 % 와 차이 ≤ 0.04 %p"],
        ["창", "10 ms", "2.76 ms 펄스의 투과면 피크 ≈ 3.06 ms. 피크가 창 끝에 걸린 경우 0 건"],
        ["표면 격자", "두 면 모두 0.25 µm × 2 µm 균일층 → 4 µm 까지 1.10 비로 성장", "검증 §4.4"],
        ["내부·void 구역", "dz 4 µm (복셀 상한), dr 1 µm (스팟), 이전 CT 연구와 같음", "3-D 미지수 상한"],
        ["τ⁻ 출력점", "각 τ 의 계산 시각에 τ(1−10⁻⁹) 추가", "주 1"],
        ["미지수", f"{min(m['n_unknowns'] for r in runs.values() for m in r['runs'].values()):,} – {max(m['n_unknowns'] for r in runs.values() for m in r['runs'].values()):,}", "unknowns_all.json"],
    ], widths=[3, 8, 6], size=8.5)
    P("솔버 변경(옵션 기본 off, 기존 동작 그대로): Numerics.surface_layer (표면 균일층 두께를 펄스폭과 무관하게 고정), Numerics.dz_surface (두 면 표면층만 세분), transmission.pulse_from_step 추가. pytest 81 개 통과(기존 78 + 새 3).")
    P("주 1 — 펌프면 프로브 값은 시뮬레이터 규약대로 \"셀 중심 + 표면 플럭스 보정 × f(t)\" 이다. 사각 펄스는 꺼지는 순간 보정이 0 이 되므로 피크는 τ 직전에 있다. τ⁻ 출력점이 없으면 계단 차분 피크가 τ 전 마지막 계단 노드에서 잡혀 최대 1 % 낮게 나온다. 직접 펄스도 같은 이유로 피크가 τ − Δt 노드에 있어 Δt/(2τ) 만큼 낮다. 그래서 아래 검증의 주 판정은 같은 시각 비교(직접 펄스의 피크 시각에서 두 곡선 비교)이고, 각자 최대값끼리의 차이는 참고로 함께 적는다.", size=9)

    # --------------------------------------------------------------------- 4
    H("4. 계산 방법 검증", 1)
    P("상세 수치: results/ct_vias_dual_pulse/validation.md, validation/*.json. 네 시험 모두 통과했다.")
    H("4.1 2-D 원기둥 + void: 9 펄스폭 직접 펄스 대 계단 차분", 2)
    P("Cu ⌀80 × 500 µm, void 축 위 반폭 20 µm × 두께 10 µm, 윗면 깊이 25 µm(공기). 직접 펄스는 같은 격자, 펄스 중 Δt = τ/100, 이후 3 %/스텝. 펌프면(반사)·반대면(투과), target·baseline 모두. 표는 표준 설정(148 스텝)의 target, 단위 %.")
    table(["τ", "반사 같은 시각", "반사 각자 최대", "투과 같은 시각", "투과 각자 최대", "r 반사 직접/계단", "r 투과 직접/계단"], [
        ["17.2 ns", "−0.160", "+0.250", "+0.064", "−0.301", "0.000 / 0.000", "+0.119 / +0.121"], ["69.0 ns", "+0.009", "+0.289", "+0.054", "−0.302", "0.000 / 0.000", "+0.119 / +0.121"],
        ["431 ns", "+0.016", "+0.133", "+0.046", "−0.300", "0.000 / 0.000", "+0.119 / +0.121"], ["1.72 µs", "+0.008", "+0.067", "+0.023", "−0.289", "+0.087 / +0.090", "+0.120 / +0.121"],
        ["6.90 µs", "+0.002", "+0.061", "−0.001", "−0.246", "+0.948 / +0.956", "+0.120 / +0.121"], ["27.6 µs", "+0.003", "+0.096", "+0.021", "−0.111", "+1.932 / +1.938", "+0.120 / +0.121"],
        ["172 µs", "+0.007", "+0.007", "−0.029", "−0.079", "+2.228 / +2.228", "+0.118 / +0.121"], ["690 µs", "+0.005", "+0.005", "+0.033", "+0.032", "+1.887 / +1.887", "+0.108 / +0.108"],
        ["2.76 ms", "+0.008", "+0.008", "+0.152", "+0.173", "+1.395 / +1.395", "+0.059 / +0.059"]], widths=[1.8, 2.3, 2.3, 2.3, 2.3, 2.9, 2.9], size=8)
    B("최악: 같은 시각 0.16 %, 각자 최대 0.30 % (baseline 포함). 기준 0.5 % 이내.")
    B("r 의 직접/계단 차이 ≤ 0.01 %p.")
    B("시간 설정 민감도(최악 각자 최대 / 같은 시각): 증가 10 % 0.30/0.16 %, 5 %(273 스텝) 0.28/0.18 %, 3 %(431 스텝) 0.27/0.18 %, 첫 스텝 0.5 ns 0.39/0.17 %. 그래서 10 % 로 정해 스텝 수를 절반으로 줄였다.")
    B("투과 피크 시각(void 없음): 짧은 펄스 0.74–0.78 ms, 690 µs 1.21 ms, 2.76 ms 3.06 ms. 모두 10 ms 창 안이다.")
    H("4.2 3-D via 1 개, 펄스 3 종", 2)
    P("173419_r6c3 (상단 5 µm 아래 ⌀27 µm void), 상단 펌프 target, 같은 3-D 격자(N 719,304). 직접 펄스는 펄스 중 Δt = τ/40, 이후 5 %/스텝. 단위 %.")
    table(["τ", "반사 같은 시각", "반사 각자 최대", "투과 같은 시각", "투과 각자 최대", "직접 실행 시간"], [
        ["17.2 ns", "−0.134", "+0.903", "+0.063", "−0.209", "35 분"], ["27.6 µs", "+0.009", "+0.009", "+0.018", "−0.030", "24 분"], ["2.76 ms", "+0.024", "+0.652", "+0.636", "+0.687", "14 분"]], widths=[2, 3, 3, 3, 3, 3], size=8.5)
    B("17.2 ns 반사의 각자 최대 +0.9 % 는 주 1 의 기준 쪽 편향이다. 같은 시각 비교는 −0.13 %.")
    B("2.76 ms 투과의 +0.64 % 는 직접 펄스 쪽 시간 오차다. 같은 조건을 2-D 로 재현해 직접 펄스를 세분하면 계단 차분 쪽으로 수렴한다: Δt = τ/40·5 % → +0.61 %, τ/100·3 % → +0.15 %, τ/400·2 % → +0.015 % (내 계산).")
    H("4.3 상하 뒤집기 상호성", 2)
    P("173419_r2c3, 펌프 반경 = 프로브 반경 = 4 µm 로 맞춰 상단·하단 펌프를 각각 3-D 로 계산했다. 연산자가 대칭이므로 흡수 파워당 투과 신호 b 와 d 가 같아야 한다. 이 via 는 void 가 없지만 벽이 상하 비대칭이다(등가 반경 상단 37.7, 하단 40.0, 최소 34.1 µm).")
    B("계단 투과 곡선 최대 차 0.004 %, 9 펄스폭 투과 피크 d/b − 1 = −0.004 … −0.005 %.")
    B("단위 시험 tests/test_cw.py::test_flipped_via_is_reciprocal: 한쪽 면 근처 void 가 있는 합성 복셀로 b = d (2 % 이내), a ≠ c 확인.")
    H("4.4 짧은 펄스 표면 격자 수렴", 2)
    P("173419_r2c3 상단 펌프 baseline, 표면층 dz 0.25 → 0.125 µm (N 357,552 → 409,968). 표준/세분 − 1 [%].")
    table(["τ"] + TAU_TXT, [["반사 피크", "+0.218", "+0.110", "+0.076", "+0.068", "+0.064", "+0.053", "+0.030", "+0.017", "+0.007"],
                            ["투과 피크", "−0.025", "−0.025", "−0.025", "−0.025", "−0.025", "−0.025", "−0.025", "−0.024", "−0.020"]], widths=[2.2] + [1.65] * 9, size=7.5)
    P("r 은 target 과 baseline 이 같은 격자라 이 오차가 대부분 상쇄된다.")

    # --------------------------------------------------------------------- 5
    H("5. 실행 기록", 1)
    wall = [r["wall_s"] / 60 for r in runs.values()]
    table(["항목", "값"], [
        ["명령", "studies/ct_vias_dual_pulse.py --all --workers 3 (미지수 큰 via 먼저, run 단위 캐시)"],
        ["기계", "Core Ultra 7 258V, 논리 코어 8, worker 당 BLAS/OMP 2 스레드"],
        ["파일럿", "3 개, 2026-11-03, 81.1 분"],
        ["본 실행", "78 개, 2026-11-03 13:31 – 11-04 22:40, 1988.9 분 (33.1 시간). 파일럿 전 예상 30–33 시간"],
        ["via 당 시간", f"최소 {min(wall):.1f} 분, 중앙값 {np.median(wall):.1f} 분, 최대 {max(wall):.1f} 분 (144619_r3c2)"],
        ["실패·재시도", "없음"],
        ["에너지 오차", "최대 3.3×10⁻¹²"],
        ["느려진 구간", "11-04 낮에 run 당 시간이 2–3 배 늘었다. 그 시간 PC 를 다른 작업에 함께 썼다(사용자 확인). 결과에는 영향이 없다."],
        ["결과 크기", "via 당 ~0.3 MB"],
    ], widths=[3, 14], size=8.5)

    # --------------------------------------------------------------------- 6
    H("6. 검출 기준", 1)
    P("피크 P = |ΔR/R| 최대, r = (P_target − P_baseline) / P_baseline, Δ = P_target − P_baseline. 보고서의 그래프는 C_TR 이 음수이므로 ΔR/R 가 음의 방향으로 그려지지만 r 은 크기 기준이다. r > 0 은 target 신호가 baseline 보다 크다는 뜻이다.")
    P("두 조건을 모두 만족하면 검출이다. via 판정은 36 칸 중 하나라도 통과하면 검출이다.")
    B("절대(잡음): |Δ(ΔR/R)| ≥ 3σ, σ = 1×10⁻⁶. 기존 detection_map.CRITERIA_DEFAULT 와 같다. |C_TR| 1.5×10⁻⁴ 에서 ΔT 차 20 mK 에 해당한다. 이전 논의의 \"20 K\" 는 이 20 mK 의 단위 착오로 판단했다. baseline 피크 자체를 10 K 로 제한하므로 차이가 20 K 일 수 없다.")
    B("상대(재현성): |r| ≥ max(3 %, 3σ_ref). σ_ref 는 81 개 baseline 피크의 via 간 상대 편차(구성·펄스폭별)다.")
    P("3 % 의 근거: 펌프 에너지 요동(모니터 정규화 후 ~0.5–1 %), 표면 산화에 따른 C_TR·R 차이, 초점·위치, via 간 형상을 합친 재현성 한계로 잡았다(가정). σ = 1×10⁻⁶ 은 수천 회 평균을 전제로 한 값이고, 공개된 Cu ns-TTR 잡음 바닥 수치는 찾지 못해(가정) 1×10⁻⁵, 1×10⁻⁷ 을 민감도로 둔다.")
    H("6.1 σ_ref", 2)
    sr = c.groupby(["config", "k"]).sigma_ref.first().unstack()
    table(["구성 \\ τ"] + TAU_TXT, [[k] + [f"{100 * sr.loc[k, i]:.2f}" for i in range(9)] for k in CONFIGS], widths=[2.2] + [1.65] * 9, size=8)
    P("표: σ_ref [%], n = 81. 투과(b, d)는 최대 1.28 % 라 임계값이 3 % 가 아니라 최대 3.8 % 까지 오른다. 반사(a, c)는 사실상 0 인데, 이는 실제로 편차가 없어서가 아니라 via 마다 baseline 반사 피크를 10 K 로 맞추는 에너지 규칙이 편차를 지운 결과다. 같은 펄스 에너지로 비교한 편차는 아래와 같다(내 계산).")
    table(["구성 \\ τ"] + TAU_TXT, [[k] + [f"{100 * sf[(k, i)]:.2f}" for i in range(9)] for k in CONFIGS], widths=[2.2] + [1.65] * 9, size=8)
    P(f"표: 같은 에너지에서의 baseline 편차 [%] (내 계산). 3 배 해도 최대 {300 * sf.max():.1f} % 로 3 % 와 비슷하다. 이 값을 σ_ref 로 바꿔 판정해도 검출 via 는 {x[x.det_fixed].id.nunique()} 개로 같다(내 계산).")
    H("6.2 잡음 조건이 요구하는 최소 |r|", 2)
    pb = c.groupby(["config", "k"]).P_base.median().unstack()
    table(["구성 \\ τ"] + TAU_TXT, [[k] + [e(pb.loc[k, i], 3) for i in range(9)] for k in CONFIGS], widths=[2.2] + [1.65] * 9, size=7.5)
    P("표: baseline 피크 |ΔR/R| 중앙값.", size=8.5, italic=True)
    table(["구성 \\ τ"] + TAU_TXT, [[k] + [(">100" if 3e-6 / pb.loc[k, i] > 1 else f"{300e-6 / pb.loc[k, i]:.2g}") for i in range(9)] for k in CONFIGS], widths=[2.2] + [1.65] * 9, size=8)
    P("표: 3σ 를 넘기는 데 필요한 최소 |r| [%] (내 계산). 투과는 짧은 펄스에서 신호가 3σ 보다 작아 r 이 아무리 커도 검출로 잡히지 않는다. 10 K 규칙 아래서는 τ ≥ 27.6 µs 부터 투과가 판정 가능하다.", size=8.5, italic=True)

    # --------------------------------------------------------------------- 7
    H("7. 결과", 1)
    H("7.1 민감도별 검출 via 수", 2)
    gs = {n: signal_groups(x, sp, n) for n in CRITERIA}
    table(["기준", "검출 수", "표면 개구", "열 흐름", "기본과 다른 via"], [[CRIT_NAME[n], int(v[f"detect_{n}"].sum()), sum(a == "표면 개구" for a in gs[n].values()), sum(a == "열 흐름" for a in gs[n].values()),
          ", ".join(("+" + i) for i in v.index if v[f"detect_{n}"][i] and not v.detect_default[i]) + " ".join(("−" + i) for i in v.index if v.detect_default[i] and not v[f"detect_{n}"][i]) or "없음"] for n in CRITERIA],
          widths=[4.8, 1.3, 1.5, 1.3, 8.1], size=8.5)
    H("7.2 기본 기준 검출 via", 2)
    rows = []
    for i in det:
        rows.append([i, f"{100 * v.max_r[i]:+.2f}", v.max_r_config[i], TAU_TXT[int(v.max_r_k[i])], v.n_hits_default[i], f"{100 * sp.top_pump_void[i]:.1f} / {100 * sp.bottom_pump_void[i]:.1f}", grp[i], ", ".join(kw[i])])
    table(["via", "최대 r [%]", "구성", "τ", "검출 칸 수 /36", "펌프 가림 상/하 [%]", "신호", "키워드"], rows, widths=[2.3, 1.4, 0.9, 1.4, 1.2, 1.8, 1.4, 6.6], size=7.5)
    H("7.3 구성 × 펄스폭별 비율 r", 2)
    P("via 를 최대 |r| 순으로 정렬했다. 동그라미는 기본 기준 검출 칸이다.")
    fig(FIG_DIR / "heatmap_r.png", "그림 1. 81 via × 9 펄스폭의 r [%]. 구성별.", 16.8)
    H("7.4 검출 칸의 분포", 2)
    fig(FIG_DIR / "mechanism.png", "그림 2. 왼쪽: 투과 r 과 펌프 가림 비율. 가운데: 상위 9 via 의 |r| 대 τ (최대 구성, 점선 3 %). 오른쪽: 구성 × 펄스폭별 검출 via 수.", 16.8)
    hc = c[c.detect_default].groupby("config").size().reindex(list(CONFIGS), fill_value=0)
    B(f"검출 칸 합계: a {hc['a']}, b {hc['b']}, c {hc['c']}, d {hc['d']}. 구성 b 는 하나도 없다.")
    H("7.5 미검출 via 중 상위", 2)
    rest = [i for i in ranked if i not in det][:10]
    table(["via", "최대 r [%]", "구성", "τ", "키워드"], [[i, f"{100 * v.max_r[i]:+.2f}", v.max_r_config[i], TAU_TXT[int(v.max_r_k[i])], ", ".join(kw[i])] for i in rest], widths=[2.4, 1.6, 1, 1.6, 10.4], size=8)
    H("7.6 보조 지표", 2)
    P("같은 펌프의 반사/투과 피크 비 변화(refl_trans_change, 펌프 에너지 요동을 상쇄)와 곡선 모양 차이(shape_diff). 각 via 의 36 칸 중 |값| 최대. 전체 값은 cases.csv.")
    aux = []
    for i in det:
        q = c[c.id == i]
        aux.append([i, f"{100 * q.refl_trans_change.abs().max():.2f}", f"{100 * q.shape_diff.abs().max():.2f}"])
    table(["via", "|반사/투과 비 변화| 최대 [%]", "shape_diff 최대 [%]"], aux, widths=[3, 5, 5], size=8.5)

    # --------------------------------------------------------------------- 8
    H("8. void 형태와 키워드", 1)
    H("8.1 키워드 규칙", 2)
    P("voxel 통계(void_stats.csv, void_components.csv)에서 규칙으로 자동 생성했다. 한 via 에 여러 키워드가 붙는다. 일부 via 만 그림과 대조했고(§12), 문턱값을 바꾸면 keywords.csv 를 다시 만들 수 있다.")
    table(["키워드", "규칙"], [
        ["void 없음", "연결 성분 0 개"],
        ["미량 void", f"부피비 < {KW['trace_frac']} %"],
        ["가운데 / 가장자리 큰 void", f"최대 성분 등가 지름 ≥ {KW['big_um']:g} µm. 중심 반경 ≤ {KW['centre_ratio']} × 평균 벽 반지름이면 가운데, 아니면 가장자리"],
        ["작은 void 전체 분포", f"⌀ < {KW['big_um']:g} µm 성분 ≥ {KW['spread_n']} 개, 그 중심 깊이 폭 ≥ 길이의 {100 * KW['spread_z']:.0f} %"],
        ["작은 void 소수", f"최대 ⌀ < {KW['big_um']:g} µm, 성분 < {KW['spread_n']} 개, 미량 아님"],
        ["상단/하단 표면 큰·작은 void", f"면에서 {KW['surf_um']:g} µm 안의 성분. 그 최대 ⌀ ≥ {KW['big_um']:g} µm 이면 큰"],
        ["상단/하단 표면 아래 void", f"면에서 {KW['near_um']:g} µm 안의 성분이 있으나 {KW['surf_um']:g} µm 안에는 없음"],
        ["상부/중부/하부 집중", f"void 부피의 {100 * KW['conc']:.0f} % 이상이 길이 삼등분 중 그 구간"],
        ["벽면 부착", "성분이 구리 벽에 닿음"],
        ["세로로 긴 void", f"⌀ ≥ {KW['tall_um']:g} µm 이고 z 길이 ≥ {KW['tall']} × 수평 지름인 성분"],
        ["다수 클러스터", f"성분 ≥ {KW['many']} 개"],
    ], widths=[5, 12], size=8.5)
    H("8.2 키워드 분포", 2)
    cnt = pd.Series([k for z in kw.values() for k in z]).value_counts()
    dcnt = pd.Series([k for i in det for k in kw[i]]).value_counts()
    table(["키워드", "via 수", "그중 기본 기준 검출"], [[k, n, int(dcnt.get(k, 0))] for k, n in cnt.items()], widths=[6, 2.5, 3.5], size=8.5)
    P("키워드 전체는 부록 A 와 keywords.csv 에 있다.")

    D.section(True)
    H("8.3 void 형태 갤러리", 2)
    P("구리 기둥을 옆에서 본 XZ 투영. 회색 = 구리, 색 = void 투영 두께(어두울수록 두껍다), 위 = 상단, 위아래 길이 500 µm, 축척 동일. 빨간 글자 = 기본 기준 검출.", size=9, after=2)
    fig(FIG_DIR / "gallery_144619.png", "그림 3. 시료 144619, 40 via", 26.0)
    D.d.add_page_break()
    fig(FIG_DIR / "gallery_173419.png", "그림 4. 시료 173419, 41 via", 26.0)
    D.section(False)

    # --------------------------------------------------------------------- 9
    H("9. 해석", 1)
    H("9.1 투과 비율은 대부분 펌프 스팟 가림이다", 2)
    dd = x[(x.config == "d") & (x.k == 8)].set_index("id")
    big = dd[dd.loss > 0.01].sort_values("loss", ascending=False)
    P("구성 d 의 r 은 9 펄스폭에서 거의 같은 값이다. 짧은 펄스의 투과 피크는 시간폭이 짧은 충격 응답이고 흡수 에너지에 비례하므로, 펄스폭에 무관한 r 은 흡수 에너지 자체가 변했다는 뜻이다. 솔버는 구리가 아닌 표면 셀의 펌프 흡수를 0 으로 둔다(ttr_sim/solver3d.py, src3[0][mat[0] != MAT_COPPER] = 0). 복셀에서 가우시안 스팟이 비구리에 가려진 비율을 계산하면 r 과 일치한다(내 계산).")
    table(["via", "하단 펌프 가림 [%]", "구성 d r (2.76 ms) [%]", "하단 프로브 가림 [%]"], [[i, f"{100 * dd.loss[i]:.2f}", f"{100 * dd.r[i]:+.2f}", f"{100 * sp.bottom_probe_void[i]:.2f}"] for i in big.index], widths=[3, 4, 4.5, 4], size=8.5)
    P("같은 void 가 구성 b 에서는 거의 안 보인다(b 의 |r| 은 하단 void via 에서 0.16 % 이하). 프로브 쪽 void 셀은 온도 평균에 그대로 들어가고 ΔR/R 계산에서 빠지지 않기 때문이다. 그래서 b ≠ d 가 된다. 이것이 §4.3 상호성 시험과 어긋나는 것은 아니다. 상호성은 흡수가 같을 때의 성질이고, 여기서는 펌프 쪽만 void 셀을 제외한다.")
    P("즉 d 의 −69.6 ~ −9.4 % 는 \"via 안의 열 흐름으로 본 void\" 가 아니라 \"표면 개구부에 펌프가 맞았다\" 는 신호다. 비슷한 것이 측정에서도 나타날 수는 있지만 크기는 개구부의 빛 흡수(구멍 안 다중 반사)에 달려 있고, 모델은 이를 0 으로 둔 극단값이다. 또 빔 위치에 민감하다. 보고된 값은 via 중심 정렬을 가정한 것이고, 예를 들어 144619_r2c2 의 void 는 중심에서 6.5 µm 떨어져 있어 몇 µm 만 어긋나도 값이 크게 달라진다(내 해석).")
    H("9.2 반사 비율은 펄스폭에 따라 변한다", 2)
    P("a, c 의 r 은 짧은 펄스에서 0 에서 커져 431 ns – 27.6 µs 부근에서 최대가 되고, 긴 펄스에서 줄어든다(그림 2 가운데). 열 확산 길이가 void 깊이에 닿아야 신호가 생기고, 너무 길면 측방 열 확산이 void 영향을 평균하기 때문이다(내 해석). 표면 바로 아래 void 는 열을 가두어 r > 0 이다. 상단 5 µm 아래 ⌀27 µm void 인 173419_r6c3 는 τ 6.9–27.6 µs 에서 최대다. 표면 프로브가 void 를 덮는 173419_r2c4 는 17.2 ns 에서 −81.2 % 인데, 프로브의 79 % 가 흡수 없는 void 셀을 보기 때문이고 실제 측정의 값으로 받아들이면 안 된다.")
    H("9.3 흡수 변화를 뺀 재판정 (내 계산)", 2)
    P("r 을 흡수 에너지 기준으로 바꾼다: r′ = (1 + r) / (1 − 가림 비율) − 1. 측정에서 흡수 에너지를 알 수 있다는 뜻이 아니라, 열 흐름 효과만 볼 때 무엇이 남는지 알아보기 위한 계산이다. 같은 기준을 적용한 결과는 다음과 같다.")
    rows = []
    for i in sorted(set(det) | set(det_norm), key=lambda z: -v.max_abs_r[z]):
        q = x[(x.id == i) & x.det_norm]
        best = q.loc[q.r_norm.abs().idxmax()] if len(q) else None
        rows.append([i, "검출" if i in det else "미검출", "검출" if i in det_norm else "미검출", len(q), f"{100 * best.r_norm:+.1f} ({best.config}, {TAU_TXT[int(best.k)]})" if best is not None else "—"])
    table(["via", "원래 판정", "재판정", "검출 칸 수", "최대 r′ [%]"], rows, widths=[3, 2, 2, 2, 5], size=8.5)
    hn = x[x.det_norm].groupby("config").size().reindex(list(CONFIGS), fill_value=0)
    P(f"재판정 검출 칸: a {hn['a']}, b {hn['b']}, c {hn['c']}, d {hn['d']}. 투과 구성은 사실상 사라지고 반사가 남는다. d 의 2 칸은 모두 173419_r2c4 이고, 복셀로 계산한 가림(71 %)과 격자에서 실제 가려진 값(r 로 본 69.6 %)의 차이가 남은 잔차다. 검출 via 는 {len(det_norm)} 개로, 144619_r2c5 가 추가된다. 다만 프로브가 void 를 덮는 비율이 큰 via(173419_r2c4 79 %, 173419_r1c4 30 %, 144619_r2c2 18 %)의 c 값은 §9.2 의 이유로 여전히 조심해서 봐야 한다.")
    H("9.4 void 깊이와 신호", 2)
    via_len = vc.id.map(s.length_um)
    edge = vc.assign(e=np.minimum(vc.z_top_um, via_len - vc.z_bottom_um)).groupby("id").e.min()
    buried = edge[edge > KW["near_um"]].index
    bmax = v.max_abs_r[buried].idxmax()
    P(f"모든 void 가 내부 void 인 via 는 {len(buried)} 개이고, 기본 기준으로 하나도 검출되지 않는다. 그중 최대 |r| 은 {bmax} 의 {100 * v.max_abs_r[bmax]:.2f} % 다. 가장 큰 내부 void(⌀38 µm, 중심 깊이 약 244 µm)를 가진 144619_r1c4 는 표면 개구 void 도 있는데, 최대 |r| 1.98 % (구성 d, 27.6 µs) 로 3 % 에 못 미친다.")
    P("각 면에서 가장 가까운 void 의 깊이와 그 면의 반사 구성(a, c) 최대 |r| 을 묶으면 다음과 같다(내 계산). 표본은 81 via × 2 면 중 void 가 있는 면이다.")
    fr = []
    for side, cfg, dep in (("top", "a", vc.z_top_um), ("bottom", "c", via_len - vc.z_bottom_um)):
        near = vc.assign(depth=dep.clip(lower=0.0)).groupby("id").depth.min()
        q = c[c.config == cfg].assign(a=lambda z: z.r.abs()).groupby("id").agg(a=("a", "max"), det=("detect_default", "any"))
        fr.append(q.join(near, how="inner"))
    fr = pd.concat(fr)
    labels = ["0.8 미만 (열림 또는 복셀 1 층 아래)", "0.8–5", "5–15", "15–40", "40–100", "100 초과"]
    fr["bin"] = pd.cut(fr.depth, [-1, 0.8, 5, 15, 40, 100, 501], labels=labels)
    gb = fr.groupby("bin", observed=False)
    table(["가장 가까운 void 깊이 [µm]", "면 수", "검출 면 수", "최대 |r| [%]", "중앙값 |r| [%]"], [[b, int(g.a.size), int(g.det.sum()), f"{100 * g.a.max():.2f}", f"{100 * g.a.median():.2f}"] for b, g in gb], widths=[6.5, 1.8, 2.2, 2.5, 2.8], size=8.5)
    P("15 µm 보다 깊은 구간에서 검출이 없는 것은 이 81 개에 그 깊이의 큰 void 가 스팟 근처에 적었기 때문이기도 하다. 이 표는 깊이 한계가 아니라 이 표본의 결과다. 깊이 한계는 void 크기와 함께 정해지며, 이번 데이터만으로는 값을 정할 수 없다. 참고로 GJ 교차 검증(축 위 단일 void, 곡선 모양 2 % 기준, 조건 다름)에서는 검출 한계 크기가 깊이 20 µm 에서 약 26 µm, 중간 깊이에서 약 50 µm 였다.")
    P("표면 근처 void 는 깊이와 스팟까지의 거리에 따라 결과가 갈린다. 아주 얕고 스팟 바로 아래면 작아도 검출되고, 몇 µm 만 깊어지거나 스팟에서 벗어나면 작은 void 는 3 % 에 못 미친다.")
    table(["via", "면", "⌀ [µm]", "깊이 [µm]", "중심 반경 [µm]", "그 면 반사 최대 r [%]", "판정"], [
        ["144619_r5c5", "상단", "3.5", "0.7", "3.9", "+5.17", "검출"], ["173419_r6c3", "상단", "26.8", "5.0", "15.5", "+3.30", "검출"], ["144619_r5c2", "상단", "6.3", "4.2", "4.2", "+1.48", "미검출"],
        ["173419_r4c1", "하단", "6.9", "3.8", "12.7", "+0.49", "미검출"], ["144619_r3c1", "상단", "3.9", "4.9", "9.9", "+0.22", "미검출"], ["144619_r5c1", "상단", "5.8", "11.1", "7.7", "+0.22", "미검출"]],
        widths=[2.8, 1.2, 1.5, 1.8, 2.6, 3.4, 1.6], size=8.5)
    P("144619_r5c5 의 void 는 구리 복셀 1 층(0.7 µm) 아래에 있어, CT 분해능 안에서는 실제로 열린 void 일 가능성도 있다(내 해석).")
    P("다만 큰 내부 void 는 투과 구성에 작지만 뚜렷한 값을 남긴다. 아래 via 는 펌프 가림이 없는데도 b 와 d 가 같은 음의 값을 보이고, 이 둘이 같다는 것은 흡수 변화가 아니라 축 방향 열 흐름이 void 에 막힌 신호라는 뜻이다(§4.3 상호성). 투과 임계값(3σ_ref ≈ 3.8 %)을 넘지 못해 판정은 미검출이지만, baseline 편차를 줄일 수 있으면(같은 via 의 기준 측정, 벽 형상 보정) 내부 void 를 보는 유일한 경로가 된다(내 해석).")
    q5 = x[(x.k == 5) & x.config.isin(["b", "d"])].pivot(index="id", columns="config", values="r")
    q5["m"] = q5[["b", "d"]].abs().min(axis=1)
    q5 = q5[[sp.top_pump_void[i] + sp.bottom_pump_void[i] < 0.005 for i in q5.index]].sort_values("m", ascending=False).head(2)
    table(["via", "b r [%] (27.6 µs)", "d r [%] (27.6 µs)", "최대 ⌀ [µm]", "최대 void 중심 깊이 [µm]"], [[i, f"{100 * q5.b[i]:+.2f}", f"{100 * q5.d[i]:+.2f}", f"{s.largest_eq_diam_um[i]:.1f}", f"{s.largest_z_center_um[i]:.0f}"] for i in q5.index], widths=[3, 3.2, 3.2, 3, 4], size=8.5)

    # --------------------------------------------------------------------- 10
    H("10. 이전 한쪽 펌프 결과와 비교", 1)
    table(["항목", "이전 (results/ct_vias)", "이번"], [
        ["펌프·프로브", "상단 한쪽, 반사", "양면 4 구성"], ["펄스", "27.6 µs 1 종", "9 종"], ["펌프/프로브 반경", "10 / 5 µm", "5 / 4 µm"], ["하단", "산화막 + 열패드 + 히트싱크", "단열"],
        ["창", "1 ms", "10 ms"], ["유리", "용융 실리카", "소다라임 k 1.1"], ["상대 기준", "2 %", "max(3 %, 3σ_ref)"], ["검출", f"{len(old_det)} 개", f"{len(det)} 개"]], widths=[4, 6, 7], size=8.5)
    P(f"이전 검출 {', '.join(old_det)} 은 이번에도 모두 검출된다. 늘어난 {len(new_only)} 개는 모두 하단 면 쪽 void 이며 구성 c, d 에서 잡힌다. 곧 양면 측정의 이득은 반대쪽 표면을 같은 방식으로 볼 수 있다는 것이다. 펌프 스팟을 5 µm 로 줄여 가림 효과가 커진 점도 함께 작용했다(내 해석). 내부 void 가 기준을 넘게 된 것은 아니다.")

    # --------------------------------------------------------------------- 11
    H("11. 한계", 1)
    for t in ("선형 모델이다. 물성의 온도 의존, 10 K 초과 영역은 다루지 않는다. 비율 r 은 C_TR 에 무관하지만 절대 기준(3σ)은 C_TR 에 비례한다.",
              "C_TR(588 nm, Cu)은 출처가 확인되지 않은 시뮬레이터 값이다(가정). 588 nm 는 Cu 띠간 흡수 끝(≈2.1 eV) 근처라 값이 파장에 민감하다.",
              "표면 개구 void: 펌프 흡수 0, 프로브는 void 셀 온도를 그대로 평균한다. 구멍 안 다중 반사와 산란은 없다(§9.1).",
              "빔은 via 중심에 정렬했다고 가정했다. 정렬 오차와 스캔은 계산하지 않았다.",
              "3-D 내부·void 구역은 4 µm 상한으로 복셀(0.70 µm)보다 거칠다. 수렴 시험은 표면층만 다뤘다. 이전 CT 연구에서 void 부피의 83–95 % 를 재현했다.",
              "펄스 시작·끝 직후 첫 ~ns 는 계단 격자가 풀지 못한다(곡선 모양 국소 차이 ~1.5 %, 피크와 r 에는 영향 없음).",
              "펌프면 피크는 시뮬레이터의 표면 플럭스 보정을 포함한 값이다(주 1).",
              "CT 분할 오차는 평가하지 않았다. 표면 개구 void 는 면에 닿은 슬라이스 라벨에 좌우되므로 특히 민감하다.",
              "하단면은 단열로 정했다. 받침대나 흡착척에 닿는 경우는 다루지 않는다.",
              "baseline 은 void 를 채운 같은 via 다. 실제 기준 via 와의 차이는 σ_ref 로만 반영했고, a, c 의 σ_ref 는 에너지 규칙 때문에 0 이다(§6.1).",
              "3 %, σ = 1×10⁻⁶ 은 실측으로 정한 값이 아니다(가정)."):
        B(t)

    # --------------------------------------------------------------------- 12
    H("12. 남은 확인 사항", 1)
    table(["#", "항목", "현재 상태", "다음 단계"], [
        ["1", "내부 void 를 투과로 볼 것인가", "큰 내부 void 는 b = d 로 −2 % 안팎을 남기지만 via 간 baseline 편차 1.3 % 때문에 기준 미달이다", "측정에서 baseline 편차를 줄일 방법(같은 via 기준, 벽 형상 보정)이 있는지 검토"],
        ["2", "키워드 표현과 문턱값", "규칙 기반이고 일부 via 만 그림과 대조했다", "완성 문서를 보며 재정리"],
    ], widths=[0.7, 4, 6.8, 5.5], size=8.5)

    H("참고", 1)
    for t in ("[1] TGV CT via 시뮬레이션 결과 보고 (results/ct_vias): §1 데이터와 방법, §3 해석의 표면 접촉 void 결론. 이전 한쪽 펌프 조건과 검출 3 개.",
              "[2] ns-TTR void 검출한계 시뮬레이션 결과 보고 (results/detection_map): 검출 기준 3σ, 10 K 스케일.",
              "[3] TGV 다중 void 검출 시뮬레이션 결과 보고 (results/superposition): 중첩 규칙, 분극률.",
              "[4] 계획서 docs/ct-vias-dual-side-pulse-plan.md: §2–§8 전체.",
              "[5] results/ct_vias_dual_pulse/validation.md, timing.md: §4, §5 의 원 수치."):
        B(t)

    # --------------------------------------------------------------------- appendix A
    D.section(True)
    H("부록 A. 81 via 판정 표", 1)
    P("최대 |r| 순. 판정 칸: 기본 / 2 % / 5 %. 펌프 가림 = 가우시안 스팟이 비구리에 걸린 비율 (내 계산).", size=9)
    rows = []
    for i in ranked:
        rows.append([i, ", ".join(kw[i]), int(s.n_components[i]), f"{s.void_fraction_pct[i]:.3f}", f"{s.largest_eq_diam_um[i]:.1f}", f"{100 * sp.top_pump_void[i]:.1f} / {100 * sp.bottom_pump_void[i]:.1f}",
                     fmt_r(v.max_r[i]), *((v.max_r_config[i], TAU_TXT[int(v.max_r_k[i])]) if v.max_abs_r[i] >= EPS_R else ("—", "—")), grp.get(i, "—"), " / ".join("O" if v[f"detect_{n}"][i] else "·" for n in ("default", "rel2pct", "rel5pct"))])
    dset = set(det)
    table(["via", "키워드", "void 수", "부피비 %", "최대 ⌀ µm", "가림 상/하 %", "최대 r %", "구성", "τ", "신호", "판정"], rows,
          widths=[2.3, 10.0, 1.0, 1.3, 1.3, 1.9, 1.5, 0.9, 1.5, 1.3, 1.6], size=7, shade=lambda ri, ci: "FBE3E6" if ranked[ri] in dset else None)

    # --------------------------------------------------------------------- appendix B
    D.d.add_page_break()
    H("부록 B. via 별 결과", 1)
    P("읽는 법: 왼쪽 = void 형태 (XZ·YZ 옆 단면 투영, 위 = 상단). 오른쪽 = 4 구성 × 9 펄스폭 ΔR/R(t) 그래프, 빨간 실선 target, 회색 점선 baseline, 파란 세로선 = τ. 가로축 로그 시간 1 ns – 10 ms, 세로축은 칸마다 다르며 왼쪽 아래에 배율을 적었다. 칸 오른쪽 아래 숫자 = r [%] = (target − baseline)/baseline. 파란 테두리·굵은 글자 = 행 최댓값, 빨간 테두리·★ = via 최댓값. 표의 분홍 칸 = 기본 기준 검출. |r| < 0.005 % 는 0.00 으로 적고 강조하지 않는다.", size=9)
    for n, cid in enumerate(sorted(v.index)):
        h = H(f"{cid}", 3)
        h.paragraph_format.page_break_before = True
        h.paragraph_format.space_before = Pt(0)
        h.paragraph_format.space_after = Pt(1)
        P(f"키워드: {', '.join(kw[cid])}", size=8.5, after=0)
        P(f"void {int(s.n_components[cid])} 개 · 부피비 {s.void_fraction_pct[cid]:.3f} % · 최대 ⌀ {s.largest_eq_diam_um[cid]:.1f} µm · 펌프 가림 상/하 {100 * sp.top_pump_void[cid]:.1f} / {100 * sp.bottom_pump_void[cid]:.1f} % · "
          f"판정 {'검출 · ' + grp[cid] + ' 신호' if v.detect_default[cid] else '미검출'} (2 %: {'O' if v.detect_rel2pct[cid] else '·'}, 5 %: {'O' if v.detect_rel5pct[cid] else '·'})", size=8.5, after=1)
        D.d.add_picture(str(VIA_DIR / f"{cid}.png"), width=Cm(27.0))
        D.d.paragraphs[-1].paragraph_format.space_after = Pt(1)
        q = c[c.id == cid]
        rr = q.pivot(index="config", columns="k", values="r")
        dt = q.pivot(index="config", columns="k", values="detect_default")
        t = D.d.add_table(rows=1, cols=10)
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        for i, h_ in enumerate(["r [%]"] + TAU_TXT):
            D.cell(t.rows[0].cells[i], h_, 7, bold=True, fill="DCE6F1")
        arr = rr.loc[list(CONFIGS)].values
        ia = np.unravel_index(int(np.argmax(np.abs(arr))), arr.shape)
        for ri, cf in enumerate(CONFIGS):
            cells = t.add_row().cells
            D.cell(cells[0], CFG_SHORT[cf], 7)
            best = int(np.argmax(np.abs(arr[ri])))
            for k in range(9):
                val = arr[ri, k]
                top = k == best and abs(val) >= EPS_R
                star = (ri, k) == tuple(ia) and abs(val) >= EPS_R
                D.cell(cells[k + 1], ("★ " if star else "") + fmt_r(val), 7, bold=top, color=RED if star else BLUE if top else None, fill="FBE3E6" if dt.loc[cf, k] else None)
        for row in t.rows:
            for i, w in enumerate([4.0] + [2.55] * 9):
                row.cells[i].width = Cm(w)
    out = OUT / f"{TITLE}.docx"
    D.d.save(out)
    return out
