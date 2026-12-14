"""Case atlas of the shallow-void study: one block (picture of the void + r against pulse width) per stored case.

No simulation is run: cases and curves come from results/shallow_void/*.jsonl (studies/shallow_void.py).

    .venv\\Scripts\\python.exe studies\\shallow_void_atlas.py            # whole atlas (Word) and the CSV
    .venv\\Scripts\\python.exe studies\\shallow_void_atlas.py --sample   # a few cases of every group, to check the layout
    .venv\\Scripts\\python.exe studies\\shallow_void_atlas.py --csv      # only the CSV
The table of contents is a Word field: open the file in Word and update fields once to fill it.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Circle, Ellipse, Rectangle  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, FuncFormatter, LogLocator, MaxNLocator, NullFormatter, NullLocator  # noqa: E402

from shallow_void import (BEAMS, DEPTHS_2D, DEPTHS_3D, DIAS_3D, EQ_DIAS_2D, OUT, RCS_3D, RR_10K, SHAPES, SPOTS, TAUS, TINY_DEPTHS, TINY_DIAS,  # noqa: E402
                          spheroid)

ATLAS = OUT / "atlas"
DOCX = ATLAS / "얕은 void 전체 케이스 결과집.docx"
CSV = ATLAS / "얕은 void 전체 케이스 r 값.csv"
SUMMARY = "얕은 void 반사 측정 시뮬레이션 보고서"
SHAPE_KO = {"sphere": "sphere", "flat": "납작한 모양 (두께:지름 1:4)", "tall": "세로로 긴 모양 (두께:지름 4:1)"}
SHAPE_SHORT = {"sphere": "sphere", "flat": "납작", "tall": "세로로 긴"}
MULTI = [("one20", "sphere 1개 (비교 기준)", "지름 20 µm sphere 1개, 중심축 위"),
         ("three", "sphere 3개", "지름 13.9 µm sphere 3개, 중심축에서 10 µm 떨어진 원 위 (총부피는 지름 20 µm sphere와 같음)"),
         ("seven", "sphere 7개", "지름 10.5 µm sphere 7개, 중심 1개 + 13 µm 떨어진 원 위 6개 (총부피는 지름 20 µm sphere와 같음)"),
         ("seven_wide", "넓게 퍼진 sphere 7개", "지름 10.5 µm sphere 7개, 중심 1개 + 26 µm 떨어진 원 위 6개 (총부피는 지름 20 µm sphere와 같음)"),
         ("pair14", "나란한 sphere 2개", "지름 14 µm sphere 2개, 중심축 양옆 9 µm"),
         ("stack10+20", "위아래로 겹친 sphere 2개", "중심축 위. 위: 지름 10 µm, 아래: 지름 20 µm(위 sphere보다 윗면이 15 µm 깊음)"),
         ("stack_top", "겹친 배치의 위 sphere만", "위아래로 겹친 배치에서 위의 지름 10 µm sphere만 남긴 것"),
         ("stack_low", "겹친 배치의 아래 sphere만", "위아래로 겹친 배치에서 아래의 지름 20 µm sphere만 남긴 것")]
BEAM_KO = ["중심", "+x 15 µm", "−x 15 µm", "+y 15 µm", "−y 15 µm"]
BEAM_COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]        # categorical slots 1-5
BEAM_MK = ["o", "s", "^", "D", "v"]
SPOT_DIA = {s: (2 * p, 2 * q) for s, (p, q) in SPOTS.items()}             # 1/e^2 diameters, um
# micro voids off the axis whose dR/R is within the grid error of 1e-6 (tiny3d_summary.txt): (spot, depth, diameter, rc)
UNSURE = {("5/4", 1, .5, 2), ("5/4", 2, .7, 2), ("5/4", 2, 1.0, 4), ("5/4", 2, 1.4, 6), ("20/10", 3, 1.4, 5)}
CRIT = [("ΔR/R 1e-6", 1e-6 / RR_10K), ("1e-5", 1e-5 / RR_10K), ("1 %", .01), ("2 %", .02), ("3 %", .03)]
CRIT[0], CRIT[1] = ("ΔR/R 10⁻⁶", CRIT[0][1]), ("ΔR/R 10⁻⁵", CRIT[1][1])
PUMP, PROBE, CU, GLASS, INK, GREY = "#f08c28", "#2a62c8", "#eccdb4", "#e4edf1", "#222222", "#777777"
YLO, YHI = 1e-4, 1e3          # r (%) axis of every graph except the surface-open group
IMG_W, IMG_H, DPI = 13.4, 4.85, 200          # cm


R_VIA, CU_60 = 40.0, math.pi * 40.0 ** 2 * 60.0          # via radius (um) and the copper volume of its top 60 um (um^3)
ZONES = ["0–5", "5–10", "10–20", "20–40", "40–65"]       # depth zones, um; a depth on a border belongs to the shallower zone
N_MAX = int(np.sum(TAUS <= 173e-6))                      # the largest r is taken over the widths up to 172.4 us, as in the summary report
CHAPTERS = {f"2.{i + 1}": f"2.{i + 1} 깊이 {z} µm" for i, z in enumerate(ZONES)}
CHAPTERS |= {"3": "3. 블라인드 테스트", "4.1": "4.1 옆으로 벗어난 void", "4.2": "4.2 여러 개로 나뉜 void",
             "4.3": "4.3 표면에 열린 void", "4.4": "4.4 sphere가 아닌 void"}


def zone(depth):
    """Index of the depth zone."""
    return next(i for i, top in enumerate((5, 10, 20, 40, 65)) if depth <= top)


def volume(v):
    return math.pi / 4 * v["dia"] ** 2 * v["thick"] if v["box"] else math.pi / 6 * v["dia"] ** 2 * v["thick"]


def dia_ratio(v):
    return 100 * v["dia"] / (2 * R_VIA)


def vol_ratio(V):
    return 100 * sum(volume(v) for v in V) / CU_60


# ------------------------------------------------------------------------------------------------ cases
def load(n):
    return [json.loads(x) for x in (OUT / n).read_text(encoding="utf-8").splitlines()]


def void(x, y, depth, deq, shape, dia, thick, box=False):
    return dict(x=x, y=y, depth=depth, deq=deq, shape=shape, dia=dia, thick=thick, box=box)


def vv(v):
    dia, thick = (v["deq"], v["thick"]) if v.get("box") else spheroid(v)
    return void(v["x"], v["y"], v["depth"], v["deq"], "open" if v.get("box") else v["shape"], dia, thick, bool(v.get("box")))


def build():
    """Every block of the atlas in document order: dict(id, group, sec, sub, spot, voids, curves=[(beam, r)], src)."""
    out = []
    rank = {s: i for i, s in enumerate(SPOTS)}, {s: i for i, s in enumerate(SHAPES)}
    A = sorted(load("lib2d.jsonl"), key=lambda o: (rank[0][o["spot"]], rank[1][o["shape"]], o["depth"], o["deq"]))
    for i, o in enumerate(A, 1):
        dia, thick = spheroid(o)
        out.append(dict(id=f"A-{i:03d}", group="A", sec=f"A{rank[0][o['spot']] * 3 + rank[1][o['shape']] + 1}", sub=o["depth"],
                        spot=o["spot"], voids=[void(0, 0, o["depth"], o["deq"], o["shape"], dia, thick)], curves=[((0, 0), o["r"])],
                        src="lib2d.jsonl", name=""))
    B = sorted(load("lib3d.jsonl"), key=lambda o: (rank[0][o["spot"]], o["depth"], o["deq"], o["rc"]))
    for i, o in enumerate(B, 1):
        out.append(dict(id=f"B-{i:03d}", group="B", sec=f"B{rank[0][o['spot']] + 1}", sub=(o["depth"], o["deq"]), spot=o["spot"],
                        voids=[void(o["rc"], 0, o["depth"], o["deq"], o["shape"], o["deq"], o["deq"])], curves=[((0, 0), o["r"])],
                        src="lib3d.jsonl", name=""))
    names = [m[0] for m in MULTI]
    C = sorted(load("multi.jsonl"), key=lambda o: (names.index(o["name"]), o["depth"]))
    for i, o in enumerate(C, 1):
        out.append(dict(id=f"C-{i:02d}", group="C", sec="C", sub=o["name"], spot=o["spot"], voids=[vv(v) for v in o["voids"]],
                        curves=[((0, 0), o["r"])], src="multi.jsonl", name=o["name"], d0=o["depth"]))
    D = sorted(load("open.jsonl"), key=lambda o: (rank[0][o["spot"]], o["voids"][0]["deq"]))
    for i, o in enumerate(D, 1):
        out.append(dict(id=f"D-{i:02d}", group="D", sec="D", sub=o["spot"], spot=o["spot"], voids=[vv(v) for v in o["voids"]],
                        curves=[((0, 0), o["r"])], src="open.jsonl", name="open"))
    G = sorted(load("tiny2d.jsonl"), key=lambda o: (rank[0][o["spot"]], rank[1][o["shape"]], o["depth"], o["deq"]))
    G += sorted(load("tiny3d.jsonl"), key=lambda o: (rank[0][o["spot"]], o["depth"], o["deq"], o["rc"]))
    for i, o in enumerate(G, 1):
        dia, thick = spheroid(o)
        out.append(dict(id=f"G-{i:03d}", group="G", spot=o["spot"], voids=[void(o["rc"], 0, o["depth"], o["deq"], o["shape"], dia, thick)],
                        curves=[((0, 0), o["r"])], src="tiny3d.jsonl" if o["rc"] else "tiny2d.jsonl", name="tiny",
                        unsure=(o["spot"], o["depth"], o["deq"], o["rc"]) in UNSURE))
    E = {}
    for o in load("blind.jsonl"):
        E.setdefault(o["id"], {})[tuple(o["beam"])] = o
    for i in sorted(E):
        o = E[i][BEAMS[0]]
        out.append(dict(id=f"E-{i + 1:02d}", group="E", sec="E", sub=i // 5, spot=o["spot"], voids=[vv(v) for v in o["voids"]],
                        curves=[(b, E[i][b]["r"]) for b in BEAMS], src="blind.jsonl", name=""))
    for c in out:
        for _, r in c["curves"]:
            assert len(r) == len(TAUS)
    assert sum(c.get("unsure", False) for c in out) == len(UNSURE)
    for c in out:
        g, v = c["group"], c["voids"][0]
        c["tiny"] = g == "G"
        c["zone"] = z = zone(min(x["depth"] for x in c["voids"]))
        c["chap"] = {"B": "4.1", "C": "4.2", "D": "4.3", "E": "3"}.get(g) or ("4.1" if v["x"] else f"2.{z + 1}" if v["shape"] == "sphere" else "4.4")
    chaps, shapes = list(CHAPTERS), list(SHAPES)
    out.sort(key=lambda c: (chaps.index(c["chap"]), c["tiny"], c["zone"] if c["chap"] in ("4.1", "4.4") else 0,
                            shapes.index(c["voids"][0]["shape"]) if c["chap"] == "4.4" else 0, c["id"]))
    return out


def appendix():
    """The check runs: F-01..20 grid refinement, F-21..27 beam offset."""
    conv = sorted(load("converge.jsonl"), key=lambda o: (o["depth"], o["deq"], -o.get("dz", 0) if "dz" in o else 1))
    chk = load("check.jsonl")
    out = [dict(id=f"F-{i:02d}", kind="grid", o=o) for i, o in enumerate(conv, 1)]
    chk.sort(key=lambda o: (-o["voids"][0]["x"], BEAMS_ORD.index(tuple(o["beam"]))))
    return out + [dict(id=f"F-{i:02d}", kind="beam", o=o) for i, o in enumerate(chk, len(out) + 1)]


BEAMS_ORD = [(0., 0.), (.01, 0.), (15., 0.), (-15., 0.), (0., 15.), (0., -15.)]


def best(r):
    """(r of largest magnitude, its pulse width) over the pulse widths up to 172.4 us."""
    r = np.asarray(r)[:N_MAX]
    i = int(np.argmax(abs(r)))
    return float(r[i]), float(TAUS[i])


def case_best(c):
    return max(((*best(r), k) for k, (_, r) in enumerate(c["curves"])), key=lambda x: abs(x[0]))


def passed(r):
    return [n for n, t in CRIT if abs(r) >= t]


def tau_txt(t):
    return f"{t * 1e9:.3g} ns" if t < 0.9995e-6 else f"{t * 1e6:.4g} µs" if t > 100e-6 else f"{t * 1e6:.3g} µs"


def small(x):
    """Three digits, or powers of ten below 1e-4."""
    return num(x) if x >= 1e-4 else sci(x)


def num(x, n=3):
    """n significant digits without an exponent."""
    if x == 0:
        return "0"
    p = max(0, n - 1 - int(math.floor(math.log10(abs(x)))))
    return f"{x:.{p}f}".replace("-", "−")


def pct(r):
    return num(100 * r) + " %"


SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"{m}×10{str(int(e)).translate(SUP)}"


# ------------------------------------------------------------------------------------------------ pictures
def style(ax, size=5.8):
    ax.tick_params(labelsize=size, length=2, width=.5, pad=1.2, colors=INK)
    for s in ax.spines.values():
        s.set_linewidth(.5)


def beam_bands(ax, spot, z0, z1, x0=0.0):
    pump, probe = SPOTS[spot]
    ax.add_patch(Rectangle((x0 - pump, z0), 2 * pump, z1 - z0, fc=PUMP, alpha=.45, lw=0, zorder=3))
    ax.add_patch(Rectangle((x0 - probe, z0), 2 * probe, z1 - z0, fc=PROBE, alpha=.75, lw=0, zorder=4))


def section_background(ax, spot, x, z0, z1):
    """Via cross-section (z downwards): glass, copper, wall lines, surface, and the beam above the surface."""
    if z1 > 0:
        ax.add_patch(Rectangle((-x, 0), 2 * x, z1, fc=GLASS, lw=0, zorder=0))
        ax.add_patch(Rectangle((-40, 0), 80, z1, fc=CU, lw=0, zorder=1))
        for s in (-40, 40):
            ax.plot([s, s], [0, z1], color="#8a5a3a", lw=.8, zorder=2)
    if z0 < 0:
        beam_bands(ax, spot, z0, 0)
        ax.plot([-x, x], [0, 0], color=INK, lw=.8, zorder=5)
    ax.set_xlim(-x, x)
    ax.set_ylim(z1, z0)
    style(ax)


def draw_void(ax, v, cx, dashed=False):
    kw = dict(fc="white", ec=INK, lw=.55, zorder=6, ls=(0, (2, 1.5)) if dashed else "-", alpha=.75 if dashed else 1)
    if v["box"]:
        ax.add_patch(Rectangle((cx - v["dia"] / 2, v["depth"]), v["dia"], v["thick"], **kw))
    else:
        ax.add_patch(Ellipse((cx, v["depth"] + v["thick"] / 2), v["dia"], v["thick"], **kw))


def side_view(ax, c, wcm, hcm):
    """Whole-width section; same scale in every block unless the void reaches deeper than the frame."""
    half, top = 52.0, -15.0
    span = 2 * half / wcm * hcm
    bottom = max(v["depth"] + v["thick"] for v in c["voids"])
    k = max(1.0, (bottom + 7 + 15) / span)
    half, span = half * k, span * k
    section_background(ax, c["spot"], half, top, top + span)
    for v in sorted(c["voids"], key=lambda v: abs(v["y"])):
        rc = math.hypot(v["x"], v["y"])
        cx, off = (rc, False) if c["group"] in "BEG" else (v["x"], abs(v["y"]) > 1e-6)
        draw_void(ax, v, cx, off)
    v = c["voids"][0]
    if len(c["voids"]) == 1 and v["dia"] < 9:
        cx = math.hypot(v["x"], v["y"])
        z = v["depth"] + v["thick"] / 2
        ax.annotate("", (cx + v["dia"] / 2 + .8, z), (cx + v["dia"] / 2 + 13, z), zorder=8,
                    arrowprops=dict(arrowstyle="-|>,head_width=.13,head_length=.2", color="#c8102e", lw=.6, shrinkA=0, shrinkB=0))
    step = 20 if k < 1.35 else 40
    ax.yaxis.set_major_locator(FixedLocator(np.arange(0, 221, step)))
    ax.yaxis.set_minor_locator(FixedLocator(np.arange(0, 221, step / 4)))
    ax.tick_params(axis="y", which="minor", length=1.2, width=.4)
    ax.xaxis.set_major_locator(FixedLocator([-40, 0, 40]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}".replace("-", "−")))
    ax.set_ylabel("깊이 (µm)", fontsize=6, labelpad=1)
    ax.set_title("옆에서 본 단면", fontsize=6.3, pad=2)


def zoom_view(ax, c, wcm, hcm):
    """The void itself, enlarged (true proportions)."""
    v = c["voids"][0]
    span = next(s for s in (5, 10, 20, 40, 80, 120, 160, 240) if v["thick"] <= .78 * s and v["dia"] <= .82 * s * wcm / hcm)
    mid = v["depth"] + v["thick"] / 2
    z0 = mid - span / 2
    if z0 < .1 * span:                        # surface nearby: keep it (and the beam) in the window
        z0 = -.14 * span
    half = span * wcm / hcm / 2
    section_background(ax, c["spot"], half, z0, z0 + span)
    draw_void(ax, v, 0.0)
    ax.yaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10], symmetric=True))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}" if x > -1e-9 else ""))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace("-", "−")))
    ax.set_title("void 확대", fontsize=6.3, pad=2)


def arrow_to(ax, x, z, length):
    ax.annotate("", (x, z), (x + length, z), zorder=8, arrowprops=dict(arrowstyle="-|>,head_width=.13,head_length=.2", color="#c8102e",
                                                                   lw=.6, shrinkA=0, shrinkB=0))


def tiny_zoom(ax, c, wcm, hcm):
    """Micro void on the axis: the top 9 um, same window in every block."""
    v, span = c["voids"][0], 10.0
    half = span * wcm / hcm / 2
    section_background(ax, c["spot"], half, -1.2, span - 1.2)
    draw_void(ax, v, 0.0)
    arrow_to(ax, v["dia"] / 2 + .12, v["depth"] + v["thick"] / 2, 1.5)
    ax.yaxis.set_major_locator(FixedLocator(range(0, 10)))
    ax.xaxis.set_major_locator(FixedLocator([-2, 0, 2]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace("-", "−")))
    ax.set_title("void 확대", fontsize=6.3, pad=2)


def tiny_off_axis(ax, ax2, c, wcm, hcm):
    """Micro void off the axis: the same x window seen from above (ax) and in section (ax2)."""
    v = c["voids"][0]
    x0, x1 = (-6, 11) if c["spot"] == "5/4" else (-6, 25)
    h = (x1 - x0) * hcm / wcm
    ax.set_facecolor(CU)
    pump, probe = SPOTS[c["spot"]]
    ax.add_patch(Circle((0, 0), pump, fc=PUMP, alpha=.3, lw=0, zorder=2))
    ax.add_patch(Circle((0, 0), pump, fill=False, ec=PUMP, lw=.9, zorder=3))
    ax.add_patch(Circle((0, 0), probe, fill=False, ec=PROBE, lw=.6, zorder=3, ls=(0, (2, 1))))
    ax.add_patch(Circle((v["x"], 0), v["dia"] / 2, fc="white", ec=INK, lw=.5, zorder=5))
    ax.set_xlim(x0, x1), ax.set_ylim(-h / 2, h / 2)
    style(ax)
    section_background(ax2, c["spot"], 60, -.15 * h, .85 * h)
    ax2.set_xlim(x0, x1)
    draw_void(ax2, v, v["x"])
    big = h / 10
    arrow_to(ax, v["x"] + v["dia"] / 2 + .1 * big, 0, 1.6 * big)
    arrow_to(ax2, v["x"] + v["dia"] / 2 + .1 * big, v["depth"] + v["thick"] / 2, 1.6 * big)
    step = 5 if c["spot"] == "5/4" else 10
    for a in (ax, ax2):
        a.xaxis.set_major_locator(FixedLocator(range(0, 30, step)))
        a.yaxis.set_major_locator(FixedLocator(range(-10, 30, 5)))
        a.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace("-", "−")))
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}" if x >= 0 else ""))
    ax.tick_params(labelbottom=False)
    ax.set_title("위에서 본 모습 (확대)", fontsize=6.3, pad=2)
    ax2.set_title("옆에서 본 단면 (확대)", fontsize=6.3, pad=2)


def top_view(ax, c):
    ax.set_facecolor(GLASS)
    ax.add_patch(Circle((0, 0), 40, fc=CU, ec="#8a5a3a", lw=.8, zorder=1))
    many = len(c["curves"]) > 1
    for v in sorted(c["voids"], key=lambda v: v["depth"] + v["thick"], reverse=True):
        ax.add_patch(Circle((v["x"], v["y"]), v["dia"] / 2, fc="white", ec=INK, lw=.6, zorder=3, alpha=.9))
    pump, probe = SPOTS[c["spot"]]
    for k, (b, _) in enumerate(c["curves"]):
        ax.add_patch(Circle(b, pump, fc=PUMP, alpha=.3, lw=0, zorder=4))
        ax.add_patch(Circle(b, pump, fill=False, ec=BEAM_COL[k] if many else PUMP, lw=.9, zorder=5))
        ax.add_patch(Circle(b, probe, fill=False, ec=PROBE, lw=.6, zorder=5, ls=(0, (2, 1))))
        if many:
            ax.text(*b, "abcde"[k], fontsize=5.5, ha="center", va="center", color=INK, zorder=7)
    ax.set_xlim(-48, 48), ax.set_ylim(-48, 48)
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(FixedLocator([-40, 0, 40]))
        a.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}".replace("-", "−")))
    style(ax)
    ax.set_title("위에서 본 모습", fontsize=6.3, pad=2)


def log_x(ax):
    ax.set_xscale("log")
    ax.set_xlim(1.2e-8, 5.2e-4)
    ax.xaxis.set_major_locator(FixedLocator([1e-7, 1e-6, 1e-5, 1e-4]))
    ax.xaxis.set_major_formatter(FixedFormatter(["100 ns", "1 µs", "10 µs", "100 µs"]))
    ax.xaxis.set_minor_locator(LogLocator(subs=range(2, 10), numticks=99))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="both", which="minor", length=1.2, width=.35)


def crit_lines(ax, sign=1):
    for n, t in CRIT:
        y = 100 * t
        big = n.startswith("ΔR/R")
        ax.axhline(y, color="#c8102e" if big else "#9a9a9a", lw=.55 if big else .4, ls=(0, (5, 2)) if big else (0, (1.2, 1.6)), zorder=1)
    for y, txt, va in ((.067, "0.067 %", "center"), (.60, "0.67 %", "top" if sign > 0 else "bottom"), (1.7, "1·2·3 %", "center")):
        ax.text(1.02, y, txt, transform=ax.get_yaxis_transform(), fontsize=5, va=va if y != .60 else "center", ha="left",
                color="#c8102e" if y < 1 else "#555555")


def graph(ax, c):
    style(ax)
    log_x(ax)
    ax.set_yscale("log")
    opened = c["group"] == "D"
    if opened:
        ax.set_ylim(250, .03)
        ticks, lab = [.1, 1, 10, 100], ["−0.1", "−1", "−10", "−100"]
    else:
        ax.set_ylim(YLO, YHI)
        ticks, lab = [1e-4, 1e-3, 1e-2, .1, 1, 10, 100, 1000], ["0.0001", "0.001", "0.01", "0.1", "1", "10", "100", "1000"]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FixedFormatter(lab))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(True, which="major", color="#e6e6e6", lw=.4, zorder=0)
    ax.set_axisbelow(True)
    many = len(c["curves"]) > 1
    for k, (_, r) in enumerate(c["curves"]):
        y = 100 * np.asarray(r) * (-1 if opened else 1)
        col, mk = (BEAM_COL[k], BEAM_MK[k]) if many else (BEAM_COL[0], "o")
        ok = y >= YLO
        ax.plot(TAUS[ok], y[ok], color=col, lw=.9, marker=mk, ms=1.9 if many else 2.2, mew=0, zorder=4, label=f"{'abcde'[k]} {BEAM_KO[k]}")
        if (~ok).any():                          # below the axis: hollow triangles on the bottom edge, so all 38 points show
            off = 1.5 * 1.5 ** (k if many else 0)
            ax.plot(TAUS[~ok], np.full((~ok).sum(), YLO * off), ls="", marker="v", ms=2.4, mfc="white", mec=col, mew=.5, zorder=4)
    crit_lines(ax, -1 if opened else 1)
    if many:
        ax.legend(fontsize=5, loc="upper left", ncol=2, frameon=False, handlelength=1.4, columnspacing=.8, labelspacing=.25, borderpad=.1)
    ax.set_xlabel("펄스폭", fontsize=6, labelpad=.5)
    ax.set_ylabel("신호 변화율 r (%)", fontsize=6, labelpad=1)


def init_worker():
    matplotlib.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False, "text.color": INK,
                                "axes.labelcolor": INK})


def save_png(fig, path):
    from io import BytesIO
    from PIL import Image
    b = BytesIO()
    fig.savefig(b, dpi=DPI)
    Image.open(b).convert("RGB").quantize(128, dither=Image.Dither.NONE).save(path, optimize=True, dpi=(DPI, DPI))


def picture(job):
    c, path = job
    init_worker()
    fig = Figure(figsize=(IMG_W / 2.54, IMG_H / 2.54))
    box = lambda x, y, w, h: fig.add_axes((x / IMG_W, y / IMG_H, w / IMG_W, h / IMG_H))
    h = IMG_H - .95
    side_view(box(.85, .5, 3.1, h), c, 3.1, h)
    if c["tiny"] and c["voids"][0]["x"]:
        tiny_off_axis(box(4.75, 2.75, 2.75, 1.65), box(4.75, .5, 2.75, 1.65), c, 2.75, 1.65)
    elif c["tiny"]:
        tiny_zoom(box(4.75, .5, 2.75, h), c, 2.75, h)
    elif c["group"] in "AD":
        zoom_view(box(4.75, .5, 2.75, h), c, 2.75, h)
    else:
        top_view(box(4.65, .5 + (h - 2.95) / 2, 2.95, 2.95), c)
    graph(box(8.7, .72, 3.8, h - .05), c)
    save_png(fig, path)
    return c["id"]


# ------------------------------------------------------------------------------------------------ CSV
def rows_csv(cases):
    head = ["장", "케이스", "묶음", "깊이 구간 (µm)", "배치", "모양", "스팟 지름 펌프/프로브 (µm)", "void 개수", "깊이 (µm)", "등가 지름 (µm)", "실제 지름 (µm)", "두께 (µm)", "직경비 (%)", "부피 비율 (%)",
            "중심축에서 거리 (µm)", "void x (µm)", "void y (µm)", "펌프 x (µm)", "펌프 y (µm)", "절대값 최대 r (%) (172.4 µs까지)", "그 펄스폭 (µs)",
            "최대 ΔR/R 차이 (절대값)", *[f"검출 기준 통과 {n}" for n, _ in CRIT], *[f"r(%) @ {t * 1e6:.6g} µs" for t in TAUS], "비고", "원자료"]
    yield head
    ko = dict(SHAPE_KO, open="표면에 열린 원통")
    mko = {m[0]: m[1] for m in MULTI} | {"tiny": "미세 void"}
    j = lambda xs: "; ".join(f"{x:.4g}" for x in xs)

    def line(chap, cid, grp, arr, spot, V, beam, r, src, note=""):
        b, t = best(r)
        return [chap, cid, grp, ZONES[zone(min(v["depth"] for v in V))], arr, ko[V[0]["shape"]], f"펌프 {SPOT_DIA[spot][0]:g}, 프로브 {SPOT_DIA[spot][1]:g}", len(V), j(v["depth"] for v in V), j(v["deq"] for v in V), j(v["dia"] for v in V),
                j(v["thick"] for v in V), j(dia_ratio(v) for v in V), f"{vol_ratio(V):.4g}", j(math.hypot(v["x"], v["y"]) for v in V), j(v["x"] for v in V), j(v["y"] for v in V),
                f"{beam[0]:g}", f"{beam[1]:g}", f"{100 * b:.6g}", f"{t * 1e6:.6g}", f"{abs(b) * RR_10K:.6g}",
                *["O" if abs(b) >= x else "X" for _, x in CRIT], *[f"{100 * x:.6g}" for x in r], note, src]

    for c in cases:
        for k, (bm, r) in enumerate(c["curves"]):
            cid = c["id"] + ("abcde"[k] if c["group"] == "E" else "")
            yield line(CHAPTERS[c["chap"]], cid, c["group"], mko.get(c["name"], "표면에 열림" if c["group"] == "D" else "단일"), c["spot"], c["voids"], bm, r, c["src"],
                       "ΔR/R 10⁻⁶ 통과 여부 불확실" if c.get("unsure") else "")
    for f in appendix():
        o = f["o"]
        if f["kind"] == "grid":
            dia, thick = spheroid(o)
            V, bm, arr, src = [void(0, 0, o["depth"], o["deq"], "sphere", dia, thick)], (0, 0), f"격자 점검 ({grid_txt(o)})", "converge.jsonl"
        else:
            V, bm, arr, src = [vv(v) for v in o["voids"]], o["beam"], "펌프 위치 점검", "check.jsonl"
        yield line("5. 부록: 점검용 계산", f["id"], "F(점검)", arr, o["spot"], V, bm, o["r"], src)


def grid_txt(o):
    return f"격자 {o['dz']:g} µm" if "dz" in o else "본 계산 설정"


def write_csv(cases):
    ATLAS.mkdir(parents=True, exist_ok=True)
    with open(CSV, "w", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerows(rows_csv(cases))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--csv", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    cases = build()
    if a.csv:
        return write_csv(cases)
    from shallow_void_atlas_docx import write_docx
    keep = cases
    if a.sample:
        ids = {f"A-{i:03d}" for i in (*range(1, 11), *range(111, 121), *range(121, 131), *range(351, 361), *range(711, 721))}
        ids |= {f"B-{i:03d}" for i in (*range(1, 6), *range(116, 121), *range(156, 161))}
        keep = [c for c in cases if c["id"] in ids or c["group"] == "D" or c["id"] in ("C-01", "C-05", "C-09", "C-13", "C-17", "C-21", "C-25",
                "C-29", "E-01", "E-02", "E-03", "E-30")]
    with tempfile.TemporaryDirectory() as td:
        jobs = [(c, f"{td}/{c['id']}.png") for c in keep]
        with ProcessPoolExecutor(a.workers) as ex:
            list(ex.map(picture, jobs, chunksize=4))
        out = a.out or DOCX
        out.parent.mkdir(parents=True, exist_ok=True)
        write_docx(keep, cases, Path(td), out)
    if not a.sample and not a.out:
        write_csv(cases)


if __name__ == "__main__":
    main()
