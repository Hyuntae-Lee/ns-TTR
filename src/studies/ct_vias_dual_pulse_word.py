"""Build the Word copy of the Claude document for the dual-side pulse study.

The Claude document's own docx export keeps the text, tables and styles but drops most appendix pictures, and its
long graph images do not fit a Word page. This rebuilds the appendix of that export: each via gets one page with the
void figure, text and r table, then one page per measurement configuration with that part of the long graph image.
Argument: path of the exported .docx.
"""
from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parents[1] / "results" / "ct_vias_dual_pulse"
FIGS = OUT / "figs"
SLICE_DIR = FIGS / "via_long_pages"
NAME = "TGV CT via 양면 펄스 시뮬레이션 결과 보고 (Word판).docx"

CONFIGS = (("a", "상단 펌프, 상단 프로브"), ("b", "상단 펌프, 하단 프로브"), ("c", "하단 펌프, 하단 프로브"), ("d", "하단 펌프, 상단 프로브"))
TEXTW, LEFT_W, EMU = 9746, 2050, 914400
PILLAR_W_IN, GRAPH_W_IN = 1.3, 6.5
TIGHT = '<w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/>'
REPORT_SECT = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" '
               'w:left="1440" w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>')
VIA_SECT = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="648" w:right="1080" w:bottom="648" '
            'w:left="1080" w:header="300" w:footer="300" w:gutter="0"/></w:sectPr>')
INTRO = ("81 개 via 를 이름 순으로 실었다. via 마다 첫 쪽에 void 형태 그림, 키워드, void 정보, 검출 케이스, 최대 r, r 표를 "
         "싣고, 이어지는 4 쪽에 구성 a – d 의 그래프 그림을 한 쪽씩 실었다.")


def gaps_between_graphs(gray: np.ndarray) -> list[int]:
    """Middle rows of the wide white bands that separate the stacked graphs (the gap under each x-axis label)."""
    blank = (gray > 250).all(axis=1)
    rows = np.flatnonzero(blank)
    groups = [g for g in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1) if len(g) >= 10]
    inner = [g for g in groups if g[0] > 0 and g[-1] < len(blank) - 1]
    return [int(g.mean()) for g in inner]


def slice_long(cid: str) -> list[Path]:
    """Cut one long image into four parts, one per configuration (same number of graphs each), at 256 colours."""
    im = Image.open(FIGS / "via_long" / f"{cid}.png").convert("RGB")
    gray = np.asarray(im.convert("L"))
    gaps = gaps_between_graphs(gray)
    per = (len(gaps) + 1) // 4
    assert len(gaps) == 4 * per - 1, (cid, len(gaps))
    cuts = [0] + [gaps[per * k - 1] for k in (1, 2, 3)] + [im.height]
    out = []
    for (c, _), top, bottom in zip(CONFIGS, cuts, cuts[1:]):
        p = SLICE_DIR / f"{cid}_{c}.png"
        im.crop((0, top, im.width, bottom)).quantize(256, dither=Image.Dither.NONE).save(p, optimize=True)
        out.append(p)
    return out


def drawing(rid: str, n: int, alt: str, w_in: float, aspect: float) -> str:
    cx, cy = int(w_in * EMU), int(w_in * aspect * EMU)
    return (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
            f'<wp:docPr id="{n}" name="image{n}" descr="{alt}"/><a:graphic><a:graphicData '
            'uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic><pic:nvPicPr>'
            f'<pic:cNvPr id="{n}" name="image{n}" descr="{alt}"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill>'
            f'<a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm>'
            f'<a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            '</pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')


def small(xml: str, half_pt: int) -> str:
    """Set the text size and tight spacing of every paragraph in a fragment."""
    sz = f'<w:sz w:val="{half_pt}"/><w:szCs w:val="{half_pt}"/>'
    xml = xml.replace("<w:rPr><w:b/><w:bCs/></w:rPr>", f"<w:rPr><w:b/><w:bCs/>{sz}</w:rPr>")
    xml = xml.replace("<w:r><w:t ", f"<w:r><w:rPr>{sz}</w:rPr><w:t ")
    return xml.replace("<w:pPr></w:pPr>", f'<w:pPr><w:spacing w:before="40" w:after="40" w:line="240" w:lineRule="auto"/></w:pPr>')


def widen(table: str) -> str:
    """Stretch a fixed-width table to the via page text width."""
    cols = [int(x) for x in re.findall(r'<w:gridCol w:w="(\d+)"/>', table)]
    k = TEXTW / sum(cols)
    table = re.sub(r'(<w:gridCol w:w=")(\d+)', lambda m: m[1] + str(int(int(m[2]) * k)), table)
    return re.sub(r'(<w:tcW w:w=")(\d+)', lambda m: m[1] + str(int(int(m[2]) * k)), table)


def via_pages(cid: str, block: str, first: bool, n: int, r_void: str, graphs: list[tuple[str, float]]) -> str:
    heading, rest = block.split("</w:p>", 1)
    tables = re.findall(r"<w:tbl>.*?</w:tbl>", rest, flags=re.S)
    assert len(tables) == 2, cid
    right = re.findall(r"<w:tc>.*?</w:tc>", tables[0], flags=re.S)[1]
    text = small(re.search(r"(<w:p>.*</w:p>)</w:tc>", right, flags=re.S)[1], 18)
    assert "키워드" in text and "최대 r" in text, cid
    brk = "" if first else "<w:pageBreakBefore/>"
    heading = heading.replace('<w:pStyle w:val="Heading3"/>',
                              f'<w:pStyle w:val="Heading3"/>{brk}<w:spacing w:before="0" w:after="60"/>')
    pic_void = drawing(r_void, n, f"{cid} void 형태", PILLAR_W_IN, 1003 / 510)
    top = ('<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="0" w:type="auto"/><w:tblLayout w:type="fixed"/>'
           f'</w:tblPr><w:tblGrid><w:gridCol w:w="{LEFT_W}"/><w:gridCol w:w="{TEXTW - LEFT_W}"/></w:tblGrid><w:tr><w:trPr>'
           f'<w:cantSplit/></w:trPr><w:tc><w:tcPr><w:tcW w:w="{LEFT_W}" w:type="dxa"/></w:tcPr><w:p><w:pPr>{TIGHT}</w:pPr>'
           f'{pic_void}</w:p></w:tc><w:tc><w:tcPr><w:tcW w:w="{TEXTW - LEFT_W}" w:type="dxa"/></w:tcPr>{text}'
           '</w:tc></w:tr></w:tbl>')
    gap = f'<w:p><w:pPr>{TIGHT}<w:rPr><w:sz w:val="12"/></w:rPr></w:pPr></w:p>'
    xml = heading + "</w:p>" + top + gap + small(widen(tables[1]), 16)
    for k, ((c, name), (rid, aspect)) in enumerate(zip(CONFIGS, graphs)):
        pic = drawing(rid, n + 1 + k, f"{cid} 구성 {c} 그래프", GRAPH_W_IN, aspect)
        xml += (f'<w:p><w:pPr><w:keepNext/><w:pageBreakBefore/>{TIGHT}</w:pPr><w:r><w:rPr><w:b/><w:bCs/><w:sz w:val="20"/>'
                f'<w:szCs w:val="20"/></w:rPr><w:t xml:space="preserve">{cid} · 구성 {c} ({name})</w:t></w:r></w:p>'
                f'<w:p><w:pPr>{TIGHT}<w:jc w:val="center"/></w:pPr>{pic}</w:p>')
    return xml


def main():
    SLICE_DIR.mkdir(exist_ok=True)
    z = zipfile.ZipFile(sys.argv[1])
    doc = z.read("word/document.xml").decode("utf-8")
    rels = z.read("word/_rels/document.xml.rels").decode("utf-8")
    styles = z.read("word/styles.xml").decode("utf-8")

    heads = list(re.finditer(r'<w:p><w:pPr><w:pStyle w:val="Heading3"/></w:pPr><w:r><w:t xml:space="preserve">'
                             r'(\d{6}_r\dc\d)</w:t>', doc))
    assert len(heads) == 81
    end = doc.index("<w:sectPr>", heads[-1].start())
    body = doc[:heads[0].start()]
    body, k = re.subn(r'(<w:t xml:space="preserve">)81 개 via 를[^<]*', lambda m: m[1] + INTRO, body)
    assert k == 1

    new_rels, media, pages = [], {}, []

    def add(rid: str, name: str, path: Path):
        new_rels.append(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                        f'relationships/image" Target="media/{name}"/>')
        media[f"word/media/{name}"] = path.read_bytes()

    for i, h in enumerate(heads):
        cid = h[1]
        stop = heads[i + 1].start() if i + 1 < 81 else end
        add(f"rIdV{i}", f"void_{cid}.png", FIGS / "pillars" / f"{cid}.png")
        graphs = []
        for (c, _), p in zip(CONFIGS, slice_long(cid)):
            add(f"rIdG{i}{c}", p.name, p)
            w, ht = Image.open(p).size
            graphs.append((f"rIdG{i}{c}", ht / w))
        pages.append(via_pages(cid, doc[h.start():stop], i == 0, 1000 + 5 * i, f"rIdV{i}", graphs))

    doc = (body + f"<w:p><w:pPr>{REPORT_SECT}</w:pPr></w:p>" + "".join(pages) + VIA_SECT + "</w:body></w:document>")
    keep = set(re.findall(r'r:embed="([^"]+)"', doc))
    rels = re.sub(r'<Relationship Id="([^"]+)"[^>]*/>', lambda m: m[0] if "/image" not in m[0] or m[1] in keep else "", rels)
    rels = rels.replace("</Relationships>", "".join(new_rels) + "</Relationships>")
    live = set(re.findall(r'Target="(media/[^"]+)"', rels))
    styles = styles.replace('w:eastAsia="Calibri"', 'w:eastAsia="맑은 고딕"').replace('<w:lang w:val="en-US"/>', '<w:lang w:val="en-US" w:eastAsia="ko-KR"/>')

    dst = OUT / NAME
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as out:
        for it in z.infolist():
            name = it.filename
            if name.startswith("word/media/") and name[5:] not in live:
                continue
            data = {"word/document.xml": doc, "word/_rels/document.xml.rels": rels, "word/styles.xml": styles}.get(name)
            out.writestr(name, z.read(name) if data is None else data.encode("utf-8"))
        for name, data in media.items():
            out.writestr(name, data, compress_type=zipfile.ZIP_STORED)
    print(dst, f"{dst.stat().st_size / 1e6:.1f} MB", len(media), "appendix pictures")


if __name__ == "__main__":
    main()
