"""Match-day wrapper for a trained policy (numpy only: no torch, no jsbsim).

  DOGFIGHT_POLICY=path/to/policy.npz python -m dogfight.player --pilot pilot.match_pilot:make
Policy file: env var DOGFIGHT_POLICY = a policy .npz in the rl.model.export format (the format DJ-25m flew in).
rules, participant note 2: the round clock and every accumulator start only once lat/lon move off the initial values; until
then the pilot holds a neutral command and does not feed its observation builder (the host streams frozen packets
between INIT and START).
"""
import os

import numpy as np

from dogfight.io.packets import Command
from rl.obs import ObsBuilder, layout_of

HERE = os.path.dirname(os.path.abspath(__file__))
BINS, DEC = 21, 6
LEVELS = np.linspace(-1.0, 1.0, BINS)


class _Policy:
    def __init__(self, state):
        self.W = [(state[f"actor.{i}.weight"], state[f"actor.{i}.bias"]) for i in range(0, 100, 2)
                  if f"actor.{i}.weight" in state]
        self.mu, self.sd = state["mu"], np.sqrt(state["var"] + 1e-8)
        self.n_hist, self.ground, self.extra = layout_of(state)

    def act(self, obs):
        x = np.clip((obs - self.mu) / self.sd, -10.0, 10.0)
        for k, (w, b) in enumerate(self.W):
            x = x @ w.T + b
            if k < len(self.W) - 1:
                x = np.tanh(x)
        return x.reshape(4, BINS).argmax(axis=1)


class MatchPilot:
    name = "policy"

    def __init__(self, path=None):
        path = path or os.environ.get("DOGFIGHT_POLICY")
        if not path:
            raise SystemExit("set DOGFIGHT_POLICY to a policy .npz (rl.model.export format)")
        self.pol = _Policy(dict(np.load(path, allow_pickle=False)))
        self.obs = ObsBuilder(self.pol.n_hist, self.pol.ground, self.pol.extra)
        self.mode = "rl"
        self.name = os.path.splitext(os.path.basename(path))[0]
        if self.pol.ground:                                  # build the recovery table now, not on the first decision (0.6 s)
            from dogfight.tactics.recovery_table import table
            table()
        print(f"[match_pilot] {self.name}: {path} inputs={self.pol.mu.shape[0]} hist={self.pol.n_hist} "
              f"ground={self.pol.ground} extra={self.pol.extra}", flush=True)

    def reset(self):
        self.obs.reset()
        self.start = None
        self.last_pos = None
        self.k = 0
        self.cmd = Command(0.0, 0.0, 0.0, 0.8)

    def act(self, o):
        if self.start is None:
            self.start = (o.lat, o.lon)
        if self.k == 0 and (o.lat, o.lon) == self.start:
            return self.cmd                                  # frozen pre-start packets: wait
        self.obs.update(o)
        self.last_pos = (o.lat, o.lon, o.alt)
        if self.k % DEC == 0:
            a = self.pol.act(self.obs.build(o))
            c = LEVELS[a]
            self.obs.push(c)
            self.cmd = Command(float(c[0]), float(c[1]), float(c[2]), float((c[3] + 1.0) / 2.0))
        self.k += 1
        return self.cmd

    def checkpoint(self, path):
        """Round memory (observation builder, frame count, start point) for a restarted process; atomic write."""
        if self.k == 0 or self.obs.last is None:
            return
        import pickle
        import time
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"t": time.time(), "obs": self.obs, "k": self.k, "start": self.start,
                         "pos": self.last_pos}, f)
        os.replace(tmp, path)

    def restore(self, path, now_wall, o, max_age_s=60.0, max_speed=700.0):
        """Resume a round in progress from our own checkpoint, if it is fresh and the aircraft could have flown from
        its saved position to the current one in the elapsed time. Frames missed while down are counted as elapsed
        (round clock), not as scored."""
        if not os.path.exists(path):
            return False
        import pickle
        from dogfight.io import geo
        with open(path, "rb") as f:
            st = pickle.load(f)
        age = now_wall - st["t"]
        if not 0.0 <= age <= max_age_s or st.get("pos") is None:
            return False
        lat, lon, alt = st["pos"]
        d = float(np.linalg.norm(geo.relative_ned(lat, lon, alt, o.lat, o.lon, o.alt)))
        if d > max_speed * age + 500.0:
            print(f"[match_pilot] checkpoint rejected: {d:.0f} m away after {age:.1f} s", flush=True)
            return False
        missed = int(round(age * 60.0))
        self.obs, self.k, self.start = st["obs"], st["k"] + missed, st["start"]
        self.obs.frames += missed
        self.obs.est.frames += missed
        self.obs.est.v_prev = None                           # no fake acceleration spike across the gap
        self.obs.vo_prev = None                              # (own acceleration of the extra block too)
        self.last_pos = (o.lat, o.lon, o.alt)
        print(f"[match_pilot] resumed round memory: {age:.1f} s old, frame {self.k}", flush=True)
        return True


def make(path=None):
    p = MatchPilot(path)
    p.reset()
    return p
