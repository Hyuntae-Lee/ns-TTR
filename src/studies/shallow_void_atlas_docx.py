"""Word pages of the shallow-void case atlas; called by shallow_void_atlas.py."""
from __future__ import annotations

import math

import numpy as np
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_ROW_HEIGHT_RULE, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

import shallow_void_atlas as A
from shallow_void import BEAMS, DEPTHS_2D, DEPTHS_3D, DIAS_3D, EQ_DIAS_2D, RCS_3D, RR_10K, SHAPES, SPOTS, TAUS, spheroid

FONT = "Malgun Gothic"
NAVY, GREY, BLACK = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0x66, 0x66, 0x66), RGBColor(0, 0, 0)
TEXT_W, PER_PAGE, ROW_H = 4.4, 5, 5.02
LV1, LV2 = "DCEBFB", "9DC8F7"            # fill of r >= 0.067 %, >= 0.67 %
SPOT_KO = {s: f"펌프 지름 {p:g} µm / 프로브 지름 {q:g} µm" for s, (p, q) in A.SPOT_DIA.items()}
SPOT_BLOCK = {s: f"펌프 지름 {p:g}, 프로브 지름 {q:g} µm" for s, (p, q) in A.SPOT_DIA.items()}


def el(tag, **kw):
    e = OxmlElement(tag)
    for k, v in kw.items():
        e.set(qn("w:" + k), str(v))
    return e


class Book:
    def __init__(self):
        d = self.d = Document()
        s = d.sections[0]
        s.page_width, s.page_height = Cm(21), Cm(29.7)
        s.left_margin = s.right_margin = Cm(1.5)
        s.top_margin, s.bottom_margin = Cm(1.2), Cm(1.3)
        s.header_distance, s.footer_distance = Cm(.5), Cm(.5)
        for name, size in (("Normal", 9.5), ("Heading 1", 16), ("Heading 2", 12.5), ("Heading 3", 10.5), ("Title", 20)):
            st = d.styles[name]
            st.font.name, st.font.size = FONT, Pt(size)
            f = st.element.get_or_add_rPr().get_or_add_rFonts()
            for k in list(f.attrib):
                if "Theme" in k:
                    del f.attrib[k]
            for k in ("eastAsia", "ascii", "hAnsi"):
                f.set(qn("w:" + k), FONT)
            pf = st.paragraph_format
            pf.space_before, pf.space_after, pf.line_spacing = Pt(0), Pt(3), 1.0
            st.element.get_or_add_pPr().append(el("w:autoSpaceDE", val=0))
            st.element.get_or_add_pPr().append(el("w:autoSpaceDN", val=0))
            if name != "Normal":
                st.font.color.rgb, st.font.bold = NAVY, True
                pf.keep_with_next = True
        d.styles["Heading 2"].paragraph_format.space_before = Pt(4)
        p = s.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self.field(p, "PAGE", "")
        self.bm = 0

    def field(self, p, code, shown):
        for kind in ("begin", None, "separate", "t", "end"):
            r = p.add_run()
            if kind is None:
                e = el("w:instrText")
                e.text = code
                e.set(qn("xml:space"), "preserve")
                r._r.append(e)
            elif kind == "t":
                r.text = shown
            else:
                r._r.append(el("w:fldChar", fldCharType=kind))

    def P(self, text="", size=None, bold=False, color=None, after=None, newpage=False, style=None):
        p = self.d.add_paragraph(style=style)
        for k, part in enumerate(text.split("**")):
            r = p.add_run(part)
            r.bold = bold or k % 2 == 1
            if size:
                r.font.size = Pt(size)
            if color is not None:
                r.font.color.rgb = color
        if after is not None:
            p.paragraph_format.space_after = Pt(after)
        p.paragraph_format.page_break_before = newpage
        return p

    def B(self, text):
        p = self.P(text, style="List Bullet")
        p.paragraph_format.space_after = Pt(1.5)
        return p

    def H(self, text, level, newpage=False):
        h = self.d.add_heading(text, level)
        h.paragraph_format.page_break_before = newpage
        return h

    def bookmark(self, p, name):
        self.bm += 1
        p._p.insert(1 if p._p.pPr is not None else 0, el("w:bookmarkStart", id=self.bm, name=name))
        p._p.append(el("w:bookmarkEnd", id=self.bm))

    @staticmethod
    def margins(t, lr=40, tb=0):
        m = el("w:tblCellMar")
        for side, w in (("top", tb), ("left", lr), ("bottom", tb), ("right", lr)):
            m.append(el("w:" + side, w=w, type="dxa"))
        t._tbl.tblPr.append(m)

    @staticmethod
    def no_split(row):
        row._tr.get_or_add_trPr().append(el("w:cantSplit"))

    def table(self, head, data, widths, size=7.5, link=None, fill=None, left=()):
        """link(i, j) -> bookmark, fill(i, j) -> hex fill, both or None."""
        t = self.d.add_table(rows=len(data) + 1, cols=len(head))
        t.style, t.alignment, t.autofit = "Table Grid", WD_TABLE_ALIGNMENT.CENTER, False
        self.margins(t, 40, 10)
        for i, row in enumerate([head] + data):
            cells = t.rows[i].cells
            self.no_split(t.rows[i])
            for j, v in enumerate(row):
                c = cells[j]
                c.width = Cm(widths[j])
                p = c.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                if j not in left or i == 0:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = p.add_run(str(v))
                r.font.size, r.bold = Pt(size), i == 0
                f = "EDEDED" if i == 0 else fill(i - 1, j) if fill else None
                if f:
                    c._tc.get_or_add_tcPr().append(el("w:shd", val="clear", color="auto", fill=f))
                a = link(i - 1, j) if link and i else None
                if a:
                    h = el("w:hyperlink", anchor=a, history=1)
                    p._p.append(h)
                    h.append(r._r)
        t.rows[0]._tr.get_or_add_trPr().append(el("w:tblHeader"))
        self.P("", size=4, after=2)
        return t

    def blocks(self, cases, figs):
        t = self.d.add_table(rows=len(cases), cols=2)
        t.alignment, t.autofit = WD_TABLE_ALIGNMENT.CENTER, False
        self.margins(t, 30)
        b = el("w:tblBorders")
        for side in ("top", "bottom", "insideH"):
            b.append(el("w:" + side, val="single", sz=4, space=0, color="BBBBBB"))
        t._tbl.tblPr.append(b)
        for c, row in zip(cases, t.rows):
            row.height, row.height_rule = Cm(ROW_H), WD_ROW_HEIGHT_RULE.EXACTLY
            self.no_split(row)
            x, y = row.cells
            x.width, y.width = Cm(TEXT_W), Cm(A.IMG_W + .15)
            x.vertical_alignment = y.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            small = c["group"] == "E"
            for k, (txt, bold) in enumerate(block_lines(c)):
                p = x.paragraphs[0] if k == 0 else x.add_paragraph()
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = Pt(13.5 if k == 0 else 8.8 if small else 10.4)
                r = p.add_run(txt)
                r.bold = bold
                r.font.size = Pt(10.5 if k == 0 else 7 if small else 8)
                if k == 0:
                    r.font.color.rgb = NAVY
                    self.bookmark(p, c["id"].replace("-", "_"))
            p = y.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            pic = p.add_run().add_picture(str(figs / f"{c['id']}.png"), width=Cm(A.IMG_W))
            pic._inline.docPr.set("descr", f"{c['id']} void 그림과 펄스폭별 r 그래프")


def block_lines(c):
    v, g, V = c["voids"][0], c["group"], c["voids"]
    r, tau, k = A.case_best(c)
    z = A.ZONES[c["zone"]]
    L = [(c["id"], True)]
    size = [f"위에서 본 지름 {v['dia']:.3g} µm", f"등가 지름 {v['deq']:.4g} µm, 두께 {v['thick']:.3g} µm"]
    ratio = ["직경비 " + ", ".join(A.num(q) for q in dict.fromkeys(A.dia_ratio(x) for x in V)) + " %",
             f"부피 비율 {A.small(A.vol_ratio(V))} %" + (" (합계)" if len(V) > 1 else "")]
    depth = f"깊이 {v['depth']:g} µm (구간 {z} µm)"
    if g in "ABG":
        body = [A.SHAPE_KO[v["shape"]], depth, *size, *ratio, "위치: 중심축 위" if not v["x"] else f"중심축에서 거리 {v['x']:g} µm"]
    elif g == "C":
        ds = sorted({x["depth"] for x in V})
        body = [next(m[1] for m in A.MULTI if m[0] == c["name"]), "깊이 " + ", ".join(f"{d:g}" for d in ds) + f" µm (구간 {z} µm)",
                "지름 " + ", ".join(f"{q:.3g}" for q in dict.fromkeys(x["deq"] for x in V)) + f" µm, {len(V)}개", *ratio]
    elif g == "D":
        eq = (1.5 * v["dia"] ** 2 * v["thick"]) ** (1 / 3)
        body = ["표면에 열린 원통", f"깊이 0 µm (구간 {z} µm)", size[0], f"등가 지름 {eq:.3g} µm, 두께 {v['thick']:.3g} µm", *ratio, "위치: 중심축 위"]
    else:
        body = [A.SHAPE_KO[v["shape"]], depth, *size, ", ".join(ratio),
                f"옆 거리 {math.hypot(v['x'], v['y']):.1f} µm (x {v['x']:g}, y {v['y']:g})".replace("-", "−")]
    L += [(x, False) for x in body]
    L.append((SPOT_BLOCK[c["spot"]], False))
    if g == "E":
        for i, (_, rr) in enumerate(c["curves"]):
            b, t = A.best(rr)
            L.append((f"{'abcde'[i]} {A.BEAM_KO[i]}: r {A.pct(b)} ({A.tau_txt(t)})", i == k))
    else:
        L.append((f"최대 r {A.pct(r)} ({A.tau_txt(tau)})", True))
    L.append((f"최대 |ΔR/R 차이| {A.sci(abs(r) * RR_10K)}", g != "E"))
    ok = A.passed(r)
    rr = ", ".join(x.split()[-1] for x in ok if "R/R" in x or x.startswith("1e") or "⁻" in x)
    pc = "·".join(x.split()[0] for x in ok if "%" in x)
    if c.get("unsure"):
        rr += " (불확실)"
    L.append(("통과: " + (", ".join(([rr] if rr else []) + ([f"{pc} %"] if pc else [])) or "없음"), False))
    return L


def shade(r):
    return LV2 if abs(r) >= A.CRIT[1][1] else LV1 if abs(r) >= A.CRIT[0][1] else None


def matrix(bk, cases, rows, cols, head0, rowname, colname, pick, w0=2.2, top=()):
    """Table of max r (%), one cell per case, linked to its block."""
    by = {pick(c): c for c in cases}
    head = [head0] + [colname(x) for x in cols] + ["케이스 번호"]
    data, cells = [[t[0], *t[1], "–"] for t in top], [None] * len(top)
    for a in rows:
        cs = [by.get((a, b)) for b in cols]
        ids = [c["id"] for c in cs if c]
        cells.append(cs)
        data.append([rowname(a)] + [A.num(100 * A.case_best(c)[0]) if c else "–" for c in cs] + [ids[0] + (f" – {ids[-1][2:]}" if len(ids) > 1 else "")])
    w = [w0] + [min(1.6, 13.2 / len(cols))] * len(cols) + [2.4]
    at = lambda i, j: cells[i][j - 1] if cells[i] and 1 <= j <= len(cols) else None
    bk.table(head, data, w, link=lambda i, j: at(i, j) and at(i, j)["id"].replace("-", "_"),
             fill=lambda i, j: at(i, j) and shade(A.case_best(at(i, j))[0]))


TABLE_NOTE = ("표의 값은 172.4 µs까지의 펄스폭 중 가장 큰 신호 변화율 r (%)이다. 옅은 파랑은 0.067 % 이상, 진한 파랑은 0.67 % 이상이다. "
              "값을 Ctrl+클릭하면 그 케이스로 간다.")


def pages(bk, cases, figs, title, h2=None, style=None):
    """Blocks of one sub-group, PER_PAGE to a page, every page with its own title line."""
    for n in range(0, len(cases), PER_PAGE):
        part = cases[n:n + PER_PAGE]
        if n == 0 and h2:
            h = bk.H(h2, 2, newpage=True)
            if style:
                h.style = bk.d.styles[style]
        rng = f"{cases[0]['id']} – {cases[-1]['id']}" if len(cases) > 1 else cases[0]["id"]
        if n == 0:
            bk.H(f"{title}   [{rng}]", 3, newpage=not h2)
        else:
            bk.P(f"{title} (이어서)", size=10.5, bold=True, color=NAVY, newpage=True)
        bk.blocks(part, figs)


def groupby(cases, key):
    out = {}
    for c in cases:
        out.setdefault(key(c), []).append(c)
    return out.items()


def front(bk, cases, figs):
    n = {g: sum(len(c["curves"]) for c in cases if c["group"] == g) for g in "ABCDEG"}
    blk = lambda *ch: sum(c["chap"].startswith(ch) and not c["tiny"] for c in cases)
    bk.P("얕은 void 시뮬레이션 전체 케이스 결과집", size=19, bold=True, color=NAVY, after=2)
    bk.P(f"요약 보고서 「{A.SUMMARY}」의 자료집이다. 계산한 {sum(n.values()):,}개 케이스를 모두 실었고, 결과의 해석은 요약 보고서에 있다.", after=4)
    bk.H("1. 조건과 검출 기준", 1)
    bk.H("계산 조건", 2)
    bk.B("구리 via 지름 80 µm × 길이 500 µm, 주위는 소다라임 유리(열전도율 1.1 W/m·K). 위아래 면으로 열이 나가지 않는다고 놓았다(양면 단열).")
    bk.B("void 안은 공기(열전도율 0.026 W/m·K). 펌프와 프로브를 같은 면에 쏘는 반사 측정이다.")
    bk.B("펄스폭은 17.24 ns – 345 µs의 38개. 펄스폭마다 void가 없을 때의 표면 온도 피크를 10 K로 맞췄다.")
    bk.B("온도 1 K당 반사율 변화(C_TR)는 −1.5×10⁻⁴ /K로 가정했다. 스팟 크기는 1/e² 지름으로 적었고, 펌프 지름 10 µm / 프로브 지름 8 µm(작은 스팟)와 펌프 지름 40 µm / 프로브 지름 20 µm(큰 스팟) 두 가지다.")
    bk.B("조사 위치: 펌프와 프로브는 항상 같은 위치에 두고, 옮길 때도 함께 옮겼다.")
    bk.B("A, D와 C·G의 중심축 배치는 2차원, 나머지는 격자가 더 성긴 3차원 계산이다. 부록의 같은 조건 비교에서 3차원 값이 약 8 % 컸다(F-26: r 7.17 %, F-27: 7.76 %).")
    bk.H("용어", 2)
    bk.B("**변화율 r** = baseline(void 없는 via) 대비 상대 변화율, (S − S₀)/S₀ × 100 (%). S는 void가 있을 때, S₀는 없을 때의 신호 피크다.")
    bk.B("**ΔR/R 차이** = void 유무에 따른 반사율 신호의 차이. 여기서는 1.5×10⁻³ × |S − S₀|/S₀이다.")
    bk.B("**깊이** = via 표면에서 void 윗면까지의 거리. **깊이 구간**은 0–5, 5–10, 10–20, 20–40, 40–65 µm이고, 경계에 있는 깊이(5, 10, 20, 40 µm)는 얕은 쪽에 넣었다. void가 여러 개면 가장 얕은 것으로 정했다.")
    bk.B("**등가 지름** = 부피가 같은 sphere(공 모양)의 지름. **직경비** = 위에서 본 void 지름 ÷ via 지름 80 µm. **부피 비율** = void 부피(여러 개면 합계) ÷ via 위쪽 60 µm의 구리 부피 301,593 µm³. 60 µm보다 깊은 부분도 void 부피에 넣었다.")
    bk.H("검출 기준", 2)
    bk.P("void의 신호가 있다고 볼 만큼 큰지 가르는 기준으로, 다섯 가지를 시도했다. ΔR/R 차이 10⁻⁵(r 0.67 %, 확실)와 10⁻⁶(r 0.067 %, 한계), 변화율 1·2·3 %. "
         "칸마다 ‘통과’에 최대 r이 넘은 기준을 적었다(10⁻⁶·10⁻⁵은 ΔR/R 차이, %는 변화율). 최대 r은 요약 보고서와 같이 172.4 µs까지의 펄스폭에서 구했고, 그래프에는 345 µs까지 38점을 모두 그렸다.", after=4)
    bk.H("케이스 번호와 실린 곳", 2)
    E = blk("3")
    bk.table(["번호", "내용", "실린 곳", "케이스 수"],
             [["A-001 – 720", "중심축 위 void 1개: 모양 3 × 깊이 12 × 등가 지름 10 × 스팟 2", f"sphere {blk('2')}개는 2장, sphere가 아닌 {blk('4.4')}개는 4.4", n["A"]],
              ["B-001 – 160", "옆으로 벗어난 sphere 1개", "4.1", n["B"]],
              ["C-01 – 32", "void 여러 개(8가지 배치)와 비교용", "4.2", n["C"]],
              ["D-01 – 08", "표면에 열린 원통", "4.3", n["D"]],
              [f"E-01a – {E}e", f"무작위로 정한 void {E}개 × 펌프 위치 5곳(a–e)", "3장, 한 칸에 다섯 곡선", n["E"]],
              ["G-001 – 348", "미세 void 1개(등가 지름 0.2–1.4 µm, 깊이 0.2–5 µm)", "2.1, 4.1, 4.4의 ‘미세 void’", n["G"]],
              ["F-01 – 27", "점검용 계산", "부록", "27 (별도)"]],
             [2.5, 7.8, 5.5, 2.0], size=8, left=(1, 2))
    bk.H("그림 읽는 법", 2, True)
    if (figs / "E-02.png").exists():
        p = bk.d.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.add_run().add_picture(str(figs / "E-02.png"), width=Cm(A.IMG_W))
    bk.B("**옆에서 본 단면**: 살구색은 구리, 하늘색은 유리, 흰색은 void. 표면 위의 파란 띠가 프로브, 그 바깥 주황 띠가 펌프의 폭이다. 실제 비율이며 눈금은 µm, 빨간 화살표는 작은 void를 가리킨다. 옆으로 벗어난 void는 그 void를 지나는 단면이고, 여러 개면 겹쳐 보이는 대로 그려 앞뒤로 벗어난 것을 점선으로 표시했다.")
    bk.B("**void 확대 / 위에서 본 모습**: void가 중심축 위에 있으면 확대한 단면(배율은 케이스마다 다름), 옆에 있거나 여러 개면 위에서 본 모습이다. 미세 void는 표면 쪽을 크게 확대했고, 옆에 있으면 위와 옆에서 본 모습을 함께 그렸다. 실선 원이 펌프, 파란 점선 원이 프로브다.")
    bk.B("**그래프**: 가로는 펄스폭, 세로는 r. 둘 다 로그 축이고 범위는 모든 케이스가 같다(D만 다름). 빨간 점선은 0.67 %와 0.067 %, 회색 점선은 1·2·3 %. 아래쪽의 빈 세모는 0.0001 %보다 작아 축 밖인 점으로, 높이에는 뜻이 없다. E의 a–e는 펌프 위치다.")
    bk.B("**D(표면에 열린 void)**는 펌프가 구멍에 닿는 광학 효과로 r이 음수다. 그래서 세로축을 −0.1 % – −100 %로 따로 잡았다.")
    bk.P(f"모든 케이스의 펄스폭별 r 값은 함께 있는 「{A.CSV.name}」에 문서와 같은 순서로 있다.", after=3)
    bk.H("목차", 2)
    bk.field(bk.d.add_paragraph(), 'TOC \\o "1-1" \\t "AtlasSection,2,AtlasZone,3" \\h \\z', "(Word에서 필드를 업데이트하면 목차가 나온다)")


def write_docx(keep, cases, figs, path):
    bk = Book()
    # Heading 2 is also used in the front pages: sections that belong in the contents get their own style
    st = bk.d.styles.add_style("AtlasSection", 1)
    st.base_style = bk.d.styles["Heading 2"]
    sz = bk.d.styles.add_style("AtlasZone", 1)
    sz.base_style = bk.d.styles["Heading 2"]
    for i in (1, 2, 3):                                  # compact contents, so that the front pages stay short
        ts = bk.d.styles.add_style(f"toc {i}", 1, builtin=True)
        ts.font.name = FONT
        ts.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), FONT)
        ts.font.size = Pt(9.5 if i == 1 else 8.5)
        ts.paragraph_format.space_after, ts.paragraph_format.left_indent = Pt(0), Cm(.6 * (i - 1))
        ts.paragraph_format.line_spacing = Pt(13 if i < 3 else 12)
    bk.d.core_properties.title = "얕은 void 시뮬레이션 전체 케이스 결과집"
    bk.d.core_properties.author = ""
    _H = bk.H

    def H(text, level, newpage=False):
        h = _H(text, level, newpage)
        if level == 2 and started:
            h.style = st
        return h
    started = False
    bk.H = H
    front(bk, cases, figs)
    started = True
    kept = {c["id"] for c in keep}
    spots = list(SPOTS)
    sub = lambda text, **k: setattr(bk.P(text, size=9.5, bold=True, after=1, **k).paragraph_format, "keep_with_next", True)
    chap = lambda ch: [c for c in cases if c["chap"] == ch]
    show = lambda cs: [c for c in cs if c["id"] in kept]
    norm, tiny = (lambda cs: [c for c in cs if not c["tiny"]]), (lambda cs: [c for c in cs if c["tiny"]])
    TD, TQ = A.TINY_DEPTHS, A.TINY_DIAS
    tiny_top = lambda sh: [("직경비 (%)", [A.num(100 * q * SHAPES[sh] ** (-1 / 3) / 80) for q in TQ]),
                           ("부피 비율 (%)", [A.small(100 * math.pi / 6 * q ** 3 / A.CU_60) for q in TQ])]

    def tiny_head(ch):
        h = bk.H(f"{ch} 미세 void ({len(tiny(chap(ch)))}칸)", 2, True)
        h.style = sz

    def tiny_blocks(ch, key, title):
        for k, g in groupby(show(tiny(chap(ch))), key):
            pages(bk, g, figs, title(k))
    v0 = lambda c: c["voids"][0]
    zn = lambda i: f"깊이 구간 {A.ZONES[i]} µm"

    # 2: on-axis spheres, one section per depth zone
    for i, z in enumerate(A.ZONES):
        ch = f"2.{i + 1}"
        cs = norm(chap(ch))
        ds = sorted({v0(c)["depth"] for c in cs})
        if i == 0:
            bk.H("2. 깊이 구간별 결과", 1, True)
            bk.P("via 중심축 위에 놓인 sphere void다(미세 void 72개 포함 312개). 펌프도 중심축에 쏜다. 깊이 구간마다 요약 표가 먼저 나오고, 케이스는 스팟 → 깊이 → 지름 순이다.", size=9)
        bk.H(A.CHAPTERS[ch] + f" ({len(chap(ch))}칸)", 2, newpage=i > 0)
        bk.P(f"구간 안의 깊이: {', '.join(f'{d}' for d in ds)} µm. " + TABLE_NOTE, size=9)
        top = [("직경비 (%)", [A.num(100 * q / 80) for q in EQ_DIAS_2D]), ("부피 비율 (%)", [A.num(100 * math.pi / 6 * q ** 3 / A.CU_60) for q in EQ_DIAS_2D])]
        for s in spots:
            sub(f"스팟 {SPOT_KO[s]}: 최대 r (%)")
            matrix(bk, [c for c in cs if c["spot"] == s], ds, EQ_DIAS_2D, "깊이＼지름", lambda d: f"{d} µm", lambda q: f"{q} µm",
                   lambda c: (v0(c)["depth"], v0(c)["deq"]), top=top)
        for (s, d), g in groupby(show(cs), lambda c: (c["spot"], v0(c)["depth"])):
            pages(bk, g, figs, f"{A.CHAPTERS[ch]}: 깊이 {d} µm, 스팟 {SPOT_KO[s]}")
        if tiny(chap(ch)):
            tiny_head(ch)
            bk.P("등가 지름 0.2–1.4 µm의 아주 작은 void다. 깊이 0.2–5 µm로 모두 0–5 µm 구간에 든다. 케이스는 스팟 → 깊이 → 지름 순이다. " + TABLE_NOTE, size=9)
            for s in spots:
                sub(f"스팟 {SPOT_KO[s]}: 최대 r (%)")
                matrix(bk, [c for c in tiny(chap(ch)) if c["spot"] == s], TD, TQ, "깊이＼지름", lambda d: f"{d:g} µm", lambda q: f"{q:g} µm",
                       lambda c: (v0(c)["depth"], v0(c)["deq"]), top=tiny_top("sphere"))
            tiny_blocks(ch, lambda c: c["spot"], lambda s: f"{ch} 미세 void, 스팟 {SPOT_KO[s]}")

    # 3: blind test
    E = chap("3")
    bk.H(A.CHAPTERS["3"], 1, True)
    bk.P("크기·깊이·모양·위치를 무작위로 정한 void 30개를 펌프 위치 다섯 곳(중심, 상하좌우 15 µm)에서 계산했다. 정답을 가린 채 깊이를 추정하는 블라인드 테스트에 쓴 것으로, "
         "여기에는 정답(실제 값)을 함께 적었다. 추정 결과는 요약 보고서에 있다. 스팟은 펌프 지름 10 µm / 프로브 지름 8 µm다. "
         "표의 a–e는 펌프 위치별 최대 r (%)이다. " + TABLE_NOTE.split(". ", 1)[1], size=9)
    data = []
    for c in E:
        v = v0(c)
        data.append([c["id"], A.SHAPE_SHORT[v["shape"]], f"{v['depth']:g}", A.ZONES[c["zone"]], f"{v['deq']:g}", A.num(A.dia_ratio(v)), A.num(A.vol_ratio([v])),
                     f"{math.hypot(v['x'], v['y']):.1f}"] + [A.num(100 * A.best(r)[0]) for _, r in c["curves"]])
    bk.table(["번호", "모양", "깊이 (µm)", "깊이 구간 (µm)", "등가 지름 (µm)", "직경비 (%)", "부피 비율 (%)", "중심축 에서 (µm)"] + [f"{'abcde'[i]} {A.BEAM_KO[i]}" for i in range(5)],
             data, [1.15, 1.4, 1.2, 1.4, 1.3, 1.3, 1.3, 1.3] + [1.45] * 5, size=7, link=lambda i, j: E[i]["id"].replace("-", "_") if j == 0 else None,
             fill=lambda i, j: shade(A.best(E[i]["curves"][j - 8][1])[0]) if j >= 8 else None)
    E5 = show(E)
    for k in range(0, len(E5), PER_PAGE):
        pages(bk, E5[k:k + PER_PAGE], figs, A.CHAPTERS["3"])

    # 4.1: off-axis spheres
    bk.H("4. 오판할 수 있는 경우", 1, True)
    bk.H(A.CHAPTERS["4.1"] + f" ({len(chap('4.1'))}칸)", 2)
    bk.P("펌프는 via 중심에 쏘고, sphere의 중심을 중심축에서 옆(+x)으로 옮겼다. 케이스는 깊이 구간 → 스팟 → 깊이 → 지름 → 거리 순이다. " + TABLE_NOTE, size=9)
    for s in spots:
        cs = [c for c in norm(chap("4.1")) if c["spot"] == s]
        sub(f"스팟 {SPOT_KO[s]}: 최대 r (%)")
        matrix(bk, cs, list(dict.fromkeys((v0(c)["depth"], v0(c)["deq"]) for c in cs)), RCS_3D, "구간 | 깊이, 지름",
               lambda x: f"{A.ZONES[A.zone(x[0])]} | {x[0]}, {x[1]} µm", lambda x: f"거리 {x} µm",
               lambda c: ((v0(c)["depth"], v0(c)["deq"]), v0(c)["x"]), w0=3.2)
    last = None
    for (z, s, d, q), g in groupby(show(norm(chap("4.1"))), lambda c: (c["zone"], c["spot"], v0(c)["depth"], v0(c)["deq"])):
        pages(bk, g, figs, f"4.1 깊이 {d} µm, 지름 {q} µm, 스팟 {SPOT_KO[s]}", f"4.1 옆으로 벗어난 void: {zn(z)}" if z != last else None, "AtlasZone")
        last = z

    tiny_head("4.1")
    bk.P("등가 지름 0.3–1.4 µm의 아주 작은 sphere를 옆으로 옮겼다. 중심축 위에서 ΔR/R 차이가 10⁻⁶에 가깝거나 넘은 크기를 골랐다. 깊이는 모두 0–5 µm 구간이다. "
         "3차원 격자가 void 부피를 실제와 다르게 잡아 신호가 최대 약 30 % 크게 나올 수 있다. 여기에는 고치지 않은 값을 실었고, 그 오차 때문에 10⁻⁶을 넘는지 "
         "확실하지 않은 5개는 ‘통과’ 줄에 ‘불확실’이라고 적었다. 케이스는 스팟 → 깊이 → 지름 → 거리 순이다. " + TABLE_NOTE + " ‘–’는 계산하지 않은 조합이다.", size=9)
    for s in spots:
        cs = [c for c in tiny(chap("4.1")) if c["spot"] == s]
        sub(f"스팟 {SPOT_KO[s]}: 최대 r (%)")
        matrix(bk, cs, list(dict.fromkeys((v0(c)["depth"], v0(c)["deq"]) for c in cs)), sorted({v0(c)["x"] for c in cs}), "깊이, 지름",
               lambda x: f"{x[0]:g}, {x[1]:g} µm", lambda x: f"거리 {x} µm", lambda c: ((v0(c)["depth"], v0(c)["deq"]), v0(c)["x"]), w0=3.2)
    tiny_blocks("4.1", lambda c: c["spot"], lambda s: f"4.1 미세 void, 스팟 {SPOT_KO[s]}")

    # 4.2: several voids
    bk.H(A.CHAPTERS["4.2"] + f" ({len(chap('4.2'))}칸)", 2, True)
    bk.P("스팟은 모두 펌프 지름 10 µm / 프로브 지름 8 µm이고 펌프는 via 중심에 쏜다. 깊이는 가장 위 void의 깊이다. 단, ‘겹친 배치의 아래 sphere만’은 그보다 15 µm 깊다. "
         + TABLE_NOTE, size=9)
    ko = {m[0]: m for m in A.MULTI}
    ds = sorted({c["d0"] for c in chap("4.2")})
    vol = {c["name"]: A.num(A.vol_ratio(c["voids"])) for c in chap("4.2")}
    matrix(bk, chap("4.2"), [m[0] for m in A.MULTI], ds, "배치 (부피 비율)", lambda m: f"{ko[m][1]} ({vol[m]} %)", lambda d: f"깊이 {d} µm",
           lambda c: (c["name"], c["d0"]), w0=5.6)
    for m, g in groupby(show(chap("4.2")), lambda c: c["name"]):
        pages(bk, g, figs, f"4.2 {ko[m][1]}")
        bk.P(ko[m][2], size=8.5, color=GREY, after=0)

    # 4.3: open at the surface
    bk.H(A.CHAPTERS["4.3"] + f" ({len(chap('4.3'))}칸)", 2, True)
    bk.P("중심축 위에 뚫린 원통 구멍으로, 두께는 지름의 절반이다. 펌프가 구멍에 닿아 신호가 줄므로 r은 음수다. 표의 값은 172.4 µs까지의 펄스폭 중 절대값이 가장 큰 r (%)이다.", size=9)
    qs = [2, 5, 10, 20]
    matrix(bk, chap("4.3"), spots, qs, "스팟", lambda s: SPOT_KO[s], lambda q: f"지름 {q} µm", lambda c: (c["spot"], v0(c)["deq"]), w0=5.6,
           top=[("직경비 (%)", [A.num(100 * q / 80) for q in qs]), ("부피 비율 (%)", [A.num(100 * math.pi / 8 * q ** 3 / A.CU_60) for q in qs])])
    for s, g in groupby(show(chap("4.3")), lambda c: c["spot"]):
        pages(bk, g, figs, f"4.3 표면에 열린 원통, 스팟 {SPOT_KO[s]}")

    # 4.4: flat and tall voids
    bk.H(A.CHAPTERS["4.4"] + f" ({len(chap('4.4'))}칸)", 2, True)
    bk.P("via 중심축 위에 놓인 납작한 void와 세로로 긴 void다. 펌프도 중심축에 쏜다. 케이스는 깊이 구간 → 모양 → 스팟 → 깊이 → 등가 지름 순이다. "
         "등가 지름이 같으면 부피 비율은 모양과 관계없이 같고, 직경비는 모양에 따라 다르다. " + TABLE_NOTE, size=9)
    for sh in ("flat", "tall"):
        for s in spots:
            sub(f"{A.SHAPE_KO[sh]}, 스팟 {SPOT_KO[s]}: 최대 r (%)", newpage=sh == "tall" and s == spots[0])
            cs = [c for c in norm(chap("4.4")) if v0(c)["shape"] == sh and c["spot"] == s]
            matrix(bk, cs, DEPTHS_2D, EQ_DIAS_2D, "구간 | 깊이", lambda d: f"{A.ZONES[A.zone(d)]} | {d} µm", lambda q: f"{q} µm",
                   lambda c: (v0(c)["depth"], v0(c)["deq"]), w0=2.4,
                   top=[("직경비 (%)", [A.num(100 * q * SHAPES[sh] ** (-1 / 3) / 80) for q in EQ_DIAS_2D]),
                        ("부피 비율 (%)", [A.num(100 * math.pi / 6 * q ** 3 / A.CU_60) for q in EQ_DIAS_2D])])
    last = None
    for (z, sh, s, d), g in groupby(show(norm(chap("4.4"))), lambda c: (c["zone"], v0(c)["shape"], c["spot"], v0(c)["depth"])):
        pages(bk, g, figs, f"4.4 {A.SHAPE_SHORT[sh]} 모양, 깊이 {d} µm, 스팟 {SPOT_KO[s]}", f"4.4 sphere가 아닌 void: {zn(z)}" if z != last else None, "AtlasZone")
        last = z

    tiny_head("4.4")
    bk.P("등가 지름 0.2–1.4 µm의 아주 작은 납작한 void와 세로로 긴 void다. 깊이는 모두 0–5 µm 구간이다. 케이스는 모양 → 스팟 → 깊이 → 등가 지름 순이다. " + TABLE_NOTE, size=9)
    for sh in ("flat", "tall"):
        for s in spots:
            sub(f"{A.SHAPE_KO[sh]}, 스팟 {SPOT_KO[s]}: 최대 r (%)")
            matrix(bk, [c for c in tiny(chap("4.4")) if v0(c)["shape"] == sh and c["spot"] == s], TD, TQ, "깊이＼등가 지름", lambda d: f"{d:g} µm",
                   lambda q: f"{q:g} µm", lambda c: (v0(c)["depth"], v0(c)["deq"]), top=tiny_top(sh))
    tiny_blocks("4.4", lambda c: (v0(c)["shape"], c["spot"]), lambda k: f"4.4 미세 void, {A.SHAPE_SHORT[k[0]]} 모양, 스팟 {SPOT_KO[k[1]]}")

    # F
    bk.H("5. 부록: 점검용 계산", 1, True)
    bk.P("결과가 계산 설정에 얼마나 흔들리는지 본 27개 계산이다. 위 케이스 수에는 넣지 않았다. 스팟은 모두 펌프 지름 10 µm / 프로브 지름 8 µm다.", size=9)
    F = A.appendix()
    grid, beam = [f for f in F if f["kind"] == "grid"], [f for f in F if f["kind"] == "beam"]
    bk.P("격자 점검: 중심축 위 sphere, 계산 격자를 바꿔 가며", size=9.5, bold=True, after=1)

    def frow(f):
        b, t = A.best(f["o"]["r"])
        return [A.pct(b), A.tau_txt(t)]
    bk.table(["번호", "깊이 (µm)", "지름 (µm)", "격자", "최대 r", "그 펄스폭"],
             [[f["id"], f["o"]["depth"], f["o"]["deq"], A.grid_txt(f["o"]), *frow(f)] for f in grid], [1.6, 2.2, 2.2, 3.6, 2.4, 2.6])
    bk.P("펌프 위치 점검: 깊이 5 µm, 지름 15 µm sphere (펌프를 옮기는 계산 방식이 맞는지 확인)", size=9.5, bold=True, after=1)
    bk.table(["번호", "void 위치 (x, y µm)", "펌프 위치 (x, y µm)", "최대 r", "그 펄스폭"],
             [[f["id"], f"{f['o']['voids'][0]['x']:g}, 0", f"{f['o']['beam'][0]:g}, {f['o']['beam'][1]:g}".replace("-", "−"), *frow(f)] for f in beam],
             [1.6, 3.6, 3.6, 2.4, 2.6])
    bk.P("F-26과 F-27은 같은 조건을 2차원과 3차원으로 계산한 짝이다(펌프 0.01 µm 이동은 3차원 계산을 쓰기 위한 것). 펄스폭별 값은 CSV에 있다.", size=8.5, color=GREY)
    bk.d.save(path)
