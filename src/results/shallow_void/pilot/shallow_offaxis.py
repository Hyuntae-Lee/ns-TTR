"""3-D check: D15 sphere, top 5 um, centre 0 / 10 / 20 um off the beam axis; is it seen as a deeper on-axis void?"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import time
import numpy as np
import shallow_pilot as S


def go(rc):
    t0 = time.time()
    c = S.cfg(5, 15, 5, 4, 2)
    c = replace(c, void=replace(c.void, r_center=rc * 1e-6), laser=replace(c.laser))
    c = replace(c, numerics=replace(c.numerics, t_end_abs=2e-4, dt_growth=1.12, dr=1e-6))
    b, v = (S.run_step_response(x, store_fields=False) for x in (S.baseline_config(c), c))
    r = []
    for tau in S.TAUS[S.TAUS < 1.5e-4]:
        p = []
        for x in (b, v):
            y = S.pulse_from_step(x.t, x.dT_pump, tau)[1]
            p.append(y.max())
        r.append((p[1] / p[0] - 1) * 100)
    return rc, r, time.time() - t0


if __name__ == "__main__":
    print("tau us", " ".join(f"{t*1e6:.3g}" for t in S.TAUS[S.TAUS < 1.5e-4][::2]))
    with ProcessPoolExecutor(3) as ex:
        for rc, r, w in ex.map(go, (0, 10, 20)):
            print("r_center", rc, f"[{w:.0f}s]", " ".join(f"{x:+.3f}" for x in r[::2]), flush=True)
