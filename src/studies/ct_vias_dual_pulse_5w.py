"""Numbers of the dual-side pulse report for a subset of pulse widths (2026-11-16: 5 of the 9 widths).

Prints every table and value of the Claude document that depends on the pulse widths. With --all it uses all 9
widths, which must reproduce the document as it was before the reduction (a check of this script).
Run from src: .venv\\Scripts\\python.exe studies\\ct_vias_dual_pulse_5w.py [--all]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "studies"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from ct_vias_dual_pulse_report import KEEP_K, SIDE, TAU_TXT, extra_analysis  # noqa: E402

OUT = SRC / "results" / "ct_vias_dual_pulse"
KS = list(range(9)) if "--all" in sys.argv else KEEP_K
CRIT = ["default", "sigma1e-5", "sigma1e-7", "rel2pct", "rel5pct", "E1K", "E50K"]
BEAM = {"173419_r2c4", "173419_r1c4", "144619_r2c2", "144619_r4c2", "144619_r3c7", "173419_r3c4", "144619_r2c5"}


def pct(x, n=2):
    return f"{100 * x:+.{n}f}".replace("-", "−")


def main():
    c0 = pd.read_csv(OUT / "cases.csv", encoding="utf-8-sig")
    sp, d0, sf = extra_analysis(c0)
    c = c0[c0.k.isin(KS)].copy()
    d = d0[d0.k.isin(KS)].copy()
    kw = pd.read_csv(OUT / "keywords.csv", encoding="utf-8-sig").set_index("id").keywords
    c["abs_r"] = c.r.abs()
    print("widths:", [TAU_TXT[k] for k in KS], " cases per via:", 4 * len(KS))

    best = c.sort_values("abs_r", ascending=False).drop_duplicates("id").set_index("id")
    det = {k: set(c[c[f"detect_{k}"]].id) for k in CRIT}
    base = det["default"]
    print("\n## 5.1 sensitivity")
    for k in CRIT:
        s = det[k]
        add, lost = sorted(s - base), sorted(base - s)
        print(f"{k}: {len(s)} beam {len(s & BEAM)} heat {len(s - BEAM)}  added {add} lost {lost}")

    print("\n## key table / 5.2 detected vias (max r over the widths)")
    order = best.loc[sorted(base)].sort_values("abs_r", ascending=False)
    for i, b in order.iterrows():
        dc = c[(c.id == i) & c.detect_default].config.value_counts().sort_index()
        print(f"{i} | {pct(b.r)} | {b.config} | {TAU_TXT[b.k]} | " + ", ".join(f"{k} ({n})" for k, n in dc.items()))
    print("\n## 5.3 detected cases per config:", c[c.detect_default].config.value_counts().reindex(list("abcd"), fill_value=0).to_dict(),
          "total", int(c.detect_default.sum()))
    print("per config x width:\n", c[c.detect_default].groupby(["config", "k"]).size().unstack(fill_value=0))

    print("\n## 5.4 top undetected")
    und = best.drop(index=list(base)).sort_values("abs_r", ascending=False).head(10)
    for i, b in und.iterrows():
        print(f"{i} | {pct(b.r)} | {b.config} | {TAU_TXT[b.k]} | {kw[i]}")

    print("\n## 5.5 aux (max over the cases)")
    for i in order.index:
        q = c[c.id == i]
        print(f"{i} | {100 * q.refl_trans_change.abs().max():.2f} | {100 * q.shape_diff.abs().max():.2f}")

    print("\n## 7.1 d r at the longest width", TAU_TXT[KS[-1]])
    for i in ["173419_r2c4", "173419_r1c4", "144619_r2c2", "144619_r4c2", "144619_r2c5", "144619_r3c7"]:
        q = c[(c.id == i) & (c.config == "d")].set_index("k").r
        print(i, pct(q[KS[-1]]), "range over widths", pct(q.min()), pct(q.max()))
    for i, cf in (("173419_r2c4", "d"), ("173419_r3c4", "d"), ("144619_r2c2", "c")):
        q = c[(c.id == i) & (c.config == cf)].sort_values("k")
        print(i, cf, " ".join(f"{TAU_TXT[k]}:{pct(r, 1)}" for k, r in zip(q.k, q.r)))
    b_low = c[(c.config == "b") & c.id.isin([v for v in BEAM if v not in ("173419_r3c4",)])].abs_r.max()
    print("b |r| on bottom-void vias max", f"{100 * b_low:.2f}")

    print("\n## 7.3 renormalised")
    dn = d[d.det_norm]
    print("vias", dn.id.nunique(), "cases per config", dn.config.value_counts().reindex(list("abcd"), fill_value=0).to_dict())
    for i, g in dn.groupby("id"):
        b = g.loc[g.r_norm.abs().idxmax()]
        print(f"{i} | {len(g)} | {pct(b.r_norm, 1)} ({b.config}, {TAU_TXT[b.k]})")
    print("d cases", sorted(set(dn[dn.config == 'd'].id)))

    print("\n## 7.4 depth")
    vc = pd.read_csv(OUT / "void_components.csv", encoding="utf-8-sig")
    st = pd.read_csv(OUT / "void_stats.csv", encoding="utf-8-sig").set_index("id")
    rows = []
    for i, g in vc.groupby("id"):
        L = st.loc[i, "length_um"]
        for face, depth, cf in (("상단", g.z_top_um.min(), "a"), ("하단", (L - g.z_bottom_um).min(), "c")):
            q = c[(c.id == i) & (c.config == cf)]
            rows.append(dict(id=i, face=face, depth=depth, r=q.abs_r.max(), det=bool(q.detect_default.any())))
    f = pd.DataFrame(rows)
    f["bin"] = pd.cut(f.depth, [-1, 0.8, 5, 15, 40, 100, 1e9], right=False,
                      labels=["0.8 미만", "0.8–5", "5–15", "15–40", "40–100", "100 초과"])
    print(f.groupby("bin", observed=False).agg(n=("r", "size"), det=("det", "sum"), mx=("r", "max"), med=("r", "median")).assign(
        mx=lambda x: (100 * x.mx).round(2), med=lambda x: (100 * x.med).round(2)).to_string())
    q = best.loc["144619_r1c4"]
    print("144619_r1c4 max", pct(q.r), q.config, TAU_TXT[q.k])
    for i, face in (("144619_r5c5", "a"), ("173419_r6c3", "a"), ("144619_r5c2", "a"), ("173419_r4c1", "c"), ("144619_r3c1", "a"), ("144619_r5c1", "a")):
        q = c[(c.id == i) & (c.config == face)]
        b = q.loc[q.abs_r.idxmax()]
        print(f"face table {i} {face}: {pct(b.r)} ({TAU_TXT[b.k]})")
    internal = []
    for i, g in f.groupby("id"):
        if (g.depth >= 15).all() and len(g) == 2:
            internal.append(i)
    ib = best.loc[[i for i in internal if i in best.index]].sort_values("abs_r", ascending=False)
    print("internal-only vias", len(internal), "max", ib.index[0], pct(ib.iloc[0].r), ib.iloc[0].config, TAU_TXT[ib.iloc[0].k])

    print("\n## 7.5 transmission")
    t = c[c.config.isin(["b", "d"])]
    print("transmission detected cases", int(t.detect_default.sum()), t[t.detect_default].config.value_counts().to_dict(),
          "vias", sorted(set(t[t.detect_default].id)))
    cov = sp[["top_pump_void", "bottom_pump_void"]].max(axis=1)
    tm = t.groupby("id").abs_r.max()
    g1 = tm[cov.reindex(tm.index) >= 0.01]
    print("cover>=1%:", len(g1), f"{100 * g1.min():.2f} – {100 * g1.max():.2f}")
    novoid = set(st.index) - set(vc.id)
    rest = tm.drop(index=list(set(g1.index) | {"144619_r1c4", "144619_r6c3"} | novoid))
    print("others", len(rest), f"max {100 * rest.max():.2f}", " none", len(novoid), f"{100 * tm.reindex(list(novoid)).max():.2f}")
    low = cov[cov < 1e-3].index
    p = t[t.id.isin(low)].pivot_table(index=["id", "k"], columns="config", values="r")
    print("b-d max for cover<0.1%:", len(low), f"{100 * (p.b - p.d).abs().max():.3f} %p")
    lowr = tm.reindex([i for i in low if i not in novoid])
    print("cover<0.1% transmission |r| max", f"{100 * lowr.max():.2f}")
    for i in ["144619_r1c4", "144619_r6c3", "173419_r4c4", "173419_r6c6"]:
        q = c[(c.id == i) & (c.config == "b")].set_index("k")
        cells = " | ".join(f"{TAU_TXT[k]}: r {pct(q.r[k])} delta {q.delta[k] * 1e6:+.2f}" for k in KS if k >= 4)
        refl = c[(c.id == i) & c.config.isin(["a", "c"])]
        print(i, cells, " refl max", " ".join(f"{cf}:{pct(refl[refl.config == cf].r.loc[refl[refl.config == cf].abs_r.idxmax()])}"
                                                   f"@{TAU_TXT[refl[refl.config == cf].k.loc[refl[refl.config == cf].abs_r.idxmax()]]}"
                                                   for cf in "ac"))
    q = c[(c.id == "144619_r1c4") & (c.config == "a")].set_index("k")
    print("144619_r1c4 a delta per width", {TAU_TXT[k]: round(q.delta[k] * 1e6, 2) for k in KS})


if __name__ == "__main__":
    main()
