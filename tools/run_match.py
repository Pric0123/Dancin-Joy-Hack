"""Run scripted rounds locally.

  python tools/run_match.py pursuit hostp2 --rounds 5 --seed 1 --acmi
  python tools/run_match.py path/to/policy.npz hostp2 --rounds 20 --acmi

p1/p2: a trained policy (.npz in the rl.model.export format), a bot name from dogfight/sim/bots.py, or module:factory.
"""
import argparse
import importlib
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dogfight.score.rules import ScoreConfig  # noqa: E402
from dogfight.sim.bots import BOTS  # noqa: E402
from dogfight.sim.match import MatchConfig, Setup, run_round  # noqa: E402


def agent_factory(spec):
    if spec.endswith(".npz"):                     # a trained policy, flown by the tournament pilot wrapper
        from pilot.match_pilot import make
        return lambda: make(spec)
    if spec in BOTS:
        return BOTS[spec]
    mod, _, attr = spec.partition(":")
    return getattr(importlib.import_module(mod), attr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("p1", help=f"policy .npz, a bot ({', '.join(BOTS)}) or module:factory")
    ap.add_argument("p2")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--geometry", default="abeam", choices=["abeam", "head_on"])
    ap.add_argument("--cone", type=float, default=1.0, help="attack cone half-angle, deg")
    ap.add_argument("--pos-sum", default="frame", choices=["frame", "second"])
    ap.add_argument("--delay", type=int, default=0, help="extra command delay, frames")
    ap.add_argument("--filter", action="store_true", help="host applies the official sample's command filter")
    ap.add_argument("--quiet", action="store_true", help="only the final tally")
    ap.add_argument("--acmi", action="store_true", help="write runs/<...>.acmi")
    a = ap.parse_args()

    f1, f2 = agent_factory(a.p1), agent_factory(a.p2)
    n1, n2 = (os.path.splitext(os.path.basename(p.split(":")[-1]))[0] for p in (a.p1, a.p2))
    rng = random.Random(a.seed)
    wins = [0, 0, 0]
    reasons = {}
    os.makedirs("runs", exist_ok=True)
    for k in range(a.rounds):
        setup = Setup.random(rng, a.geometry)
        cfg = MatchConfig(score=ScoreConfig(cone_half_deg=a.cone, pos_sum=a.pos_sum), cmd_delay_frames=a.delay,
                          host_filter=a.filter,
                          acmi_path=f"runs/{n1}_vs_{n2}_s{a.seed}_r{k}.acmi" if a.acmi else None)
        t0 = time.perf_counter()
        res = run_round(f1(), f2(), setup, cfg)
        wins[res.winner] += 1
        key = f"P{res.winner} {res.reason}"
        reasons[key] = reasons.get(key, 0) + 1
        if not a.quiet:
            print(f"[round {k}] range={setup.range_ft:.0f}ft alt={setup.alt_ft:.0f}ft side={setup.side} "
                  f"({time.perf_counter() - t0:.1f}s wall)")
            print(res.summary())
    print(f"P1({n1}) {wins[1]} - {wins[2]} P2({n2}), draws {wins[0]}   " +
          ", ".join(f"{k}: {v}" for k, v in sorted(reasons.items())))


if __name__ == "__main__":
    main()
