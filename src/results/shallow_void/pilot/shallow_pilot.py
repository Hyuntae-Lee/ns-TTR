"""2-D pilot for the shallow (<= 65 um) study: spheres on the axis, reflection, step response -> any pulse width."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
sys.path[:0] = [r"D:\projects\ns-TTR Simulator\git\src", r"D:\projects\ns-TTR Simulator\git\src\studies"]
import numpy as np
import ct_vias_dual_pulse as D
from ttr_sim import VoidSpec
from ttr_sim.materials import AIR, COPPER
from ttr_sim.solver import baseline_config
from ttr_sim.transmission import cw_config, pulse_from_step, run_step_response

UM = 1e-6
HERE = Path(__file__).parent
TAUS = np.geomspace(17.2e-9, 345e-6, 25)
DT0 = 1e-9


def cfg(depth, dia, pump, probe, dz):
    v = VoidSpec(enabled=True, depth=depth * UM, thickness=dia * UM, r_half=dia / 2 * UM, k=0.026, rho_cp=AIR.rho_cp, shape="ellipse")
    return cw_config(power=1.0, void=v, dt_growth=1.08, fo=DT0 * COPPER.alpha / (dz * UM) ** 2, reflectivity=0.6, L=500 * UM,
                     R_cu=40 * UM, pump_radius=pump * UM, probe_w=probe * UM, t_end=0.5e-3, dz=dz * UM, dz_surface=0.25 * UM,
                     dr=0.5 * UM, far_layer=2 * UM, surface_layer=2 * UM, copper=COPPER, silica=D.GLASS, beam="gaussian", c_tr=-1.5e-4)


def run(a):
    depth, dia, pump, probe, dz = a
    t0 = time.time()
    c = cfg(*a)
    b, v = run_step_response(baseline_config(c), store_fields=False), run_step_response(c, store_fields=False)
    r = []
    for tau in TAUS:
        pb, pv = (np.max(pulse_from_step(x.t, x.dT_pump, tau)[1]) for x in (b, v))
        r.append(pv / pb - 1)
    return dict(depth=depth, dia=dia, pump=pump, probe=probe, dz=dz, r=r, n=len(b.t), wall=time.time() - t0)


def main():
    jobs = []
    if sys.argv[1] == "test":
        jobs = [(10, 10, 5, 4, 1), (10, 10, 5, 4, 0.5), (40, 20, 5, 4, 2), (40, 20, 5, 4, 1)]
    else:
        for d in (2, 5, 10, 15, 20, 30, 40, 50):
            for q in (5, 10, 15, 20, 30):
                jobs.append((d, q, 5, 4, 1))
        for pump, probe in ((10, 5), (20, 10), (30, 20)):
            for d in (5, 10, 20, 40):
                for q in (10, 20, 30):
                    jobs.append((d, q, pump, probe, 1))
    with ProcessPoolExecutor(4) as ex:
        out = list(ex.map(run, jobs))
    json.dump(dict(taus=TAUS.tolist(), rows=out), open(HERE / f"shallow_{sys.argv[1]}.json", "w"))
    print("tau us", " ".join(f"{t*1e6:.3g}" for t in TAUS[::3]))
    for o in out:
        r = np.array(o["r"]) * 100
        print(f"d{o['depth']:>3} D{o['dia']:>3} w{o['pump']}/{o['probe']} dz{o['dz']} [{o['wall']:.0f}s] max {r[np.argmax(abs(r))]:+.2f}% |", " ".join(f"{x:+.2f}" for x in r[::3]), flush=True)


if __name__ == "__main__":
    main()
