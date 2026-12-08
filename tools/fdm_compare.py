"""Open-loop FDM comparison: JSBSim (dogfight.sim.aircraft.Aircraft defaults = the match model: gear up, tanks locked full) vs our GPU
F16Batch, same initial state and the same command every frame. Prints altitude, KCAS, nz, alpha, weight side by side.

  python tools/fdm_compare.py
"""
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)

from dogfight.io.packets import Command  # noqa: E402
from dogfight.sim.aircraft import Aircraft  # noqa: E402
from gpusim.fdm import F16Batch  # noqa: E402

SCEN = {
    "loop (wings level, full aft, full thr)": lambda t: (0.0, -1.0, 0.0, 1.0),
    "turn (bank ~80, full aft, full thr)": lambda t: (0.6, 0.0, 0.0, 1.0) if t < 1.2 else (0.0, -1.0, 0.0, 1.0),
    "turn idle (bank ~80, full aft, idle)": lambda t: (0.6, 0.0, 0.0, 0.0) if t < 1.2 else (0.0, -1.0, 0.0, 0.0),
    "level-ish (neutral, thr 0.8)": lambda t: (0.0, 0.0, 0.0, 0.8),
    "loaded RIGHT roll (full aft 3 s, then +1 aileron)": lambda t: (0.0 if t < 3 else 1.0, -1.0, 0.0, 1.0),
    "loaded LEFT roll (full aft 3 s, then -1 aileron)": lambda t: (0.0 if t < 3 else -1.0, -1.0, 0.0, 1.0),
}


def run(name, fn, T=40.0, alt_ft=15000.0, every=300):
    ac = Aircraft(24.0, 121.0, alt_ft, 0.0, vc_kts=340.0)
    f = ac.fdm
    vt0 = f["velocities/vt-fps"]
    g = F16Batch(1, "cuda")
    t1 = lambda x: torch.tensor([x], device="cuda", dtype=torch.float32)
    g.reset(t1(alt_ft), t1(0.0), t1(vt0))
    print(f"\n== {name}   (JSBSim | GPU)")
    n = int(T * 60)
    for k in range(n):
        c = fn(k / 60.0)
        ac.apply(Command(*c))
        ac.step()
        g.step(torch.tensor([c], device="cuda", dtype=torch.float32))
        if k % every == every - 1:
            P = g.P
            print(f"t {k / 60 + 1 / 60:5.1f}s alt {f['position/h-sl-ft']:7.0f} | {float(-g.pos[0, 2]):7.0f} ft   "
                  f"KCAS {f['velocities/vc-kts']:5.0f} | {float(P['velocities/vc-fps'][0]) * 0.592484:5.0f}   "
                  f"nz {-f['accelerations/n-pilot-z-norm']:5.2f} | {float(g.nz()[0]):5.2f}   "
                  f"alpha {f['aero/alpha-deg']:5.1f} | {float(P['aero/alpha-deg'][0]):5.1f}   "
                  f"W {f['inertia/weight-lbs']:6.0f} | {float(g.weight_lbs()[0]):6.0f}   "
                  f"phi {f['attitude/phi-deg']:7.1f} | {math.degrees(float(g.euler()[0][0])):7.1f}  "
                  f"p {f['velocities/p-rad_sec']:5.2f} | {float(g.pqr[0, 0]):5.2f}", flush=True)


if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    for k, fn in SCEN.items():
        if only in k:
            run(k, fn, T=8.0 if "roll" in k else 40.0, every=30 if "roll" in k else 300)
