"""Aegis-scored 1v1 environment for reinforcement learning (CPU JSBSim reference of the GPU training world).

One decision every 6 sim frames (10 Hz), action held between decisions. The learner flies P1 with direct stick
(aileron / elevator / rudder in [-1, 1], throttle in [0, 1]); the opponent is any agent with act(obs) at 60 Hz.
Observation uses only what the host sends (own state + his position/velocity) plus our own estimates.

Reward (official tournament scoring):
  per step   (dS_adv_me - dS_adv_him) / s_scale, with S_adv = W_time T_att - W_G T_G + W_pos sum(P_t) under
             ScoreConfig (10000 / 100 / 1, sum(P_t) per frame)
  terminal   +win / -loss by the official round rules (kill, crash, collision and timeout on S_adv), 0 draw;
             collide='avoid' (default) makes every collision a loss (no ramming)
"""
import math
import random
from dataclasses import dataclass

import numpy as np

from dogfight.io.packets import Command, obs_from_raw
from dogfight.io.units import DEG
from dogfight.score.rules import ScoreConfig, Scorer
from dogfight.sim.aircraft import Aircraft
from dogfight.sim.match import REF_LAT, REF_LON, Setup, place

from .obs import ObsBuilder

DECIMATION = 6
BINS = 21
LEVELS = np.linspace(-1.0, 1.0, BINS)


def action_to_command(a):
    """a: 4 bin indices -> Command (throttle bins mapped onto [0, 1])."""
    ail, ele, rud, thr = (LEVELS[int(i)] for i in a)
    return Command(float(ail), float(ele), float(rud), float((thr + 1.0) / 2.0))


@dataclass
class EnvConfig:
    reading: str = "frame"        # 'frame' | 'second' | 'mix' (average of both)
    s_scale: float = 10000.0
    win: float = 10.0
    loss: float = -10.0
    max_s: float = 300.0
    geometry: str = "abeam"
    ground: bool = False          # observation carries the ground-awareness block (rl/obs.py ground_features)
    n_hist: int = 0               # remembered own commands in the observation (executed, newest first)
    extra: bool = False           # extra relative-motion block (rl/obs.py extra_features)
    collide: str = "avoid"        # 'avoid': a collision is a loss whatever S_adv says | 'score': official rule
    aim_scale: float = 0.0        # potential-based aim shaping: r += aim_scale * (phi_now - phi_prev),
                                  # phi = (1 + cos TA)/2 * clip(1 - R/3000 m, 0, 1); telescopes, so bounded per episode


class DuelEnv:
    def __init__(self, opponent_factory, cfg: EnvConfig = None, seed: int = 0):
        self.cfg = cfg or EnvConfig()
        self.opp_factory = opponent_factory
        self.rng = random.Random(seed)
        self.ref = (REF_LAT * DEG, REF_LON * DEG, 0.0)
        self.obs_b = ObsBuilder(self.cfg.n_hist, self.cfg.ground, self.cfg.extra)

    def _adv(self, tally, g_frames):
        c, w = self.cfg, self.scorer.cfg
        pos = tally.pos_sum_frame
        a = w.w_time * tally.attack_frames / 60.0 - w.w_g * g_frames / 60.0
        if c.reading == "frame":
            return a + w.w_pos * pos
        if c.reading == "second":
            return a + w.w_pos * pos / 60.0
        return a + 0.5 * (w.w_pos * pos + w.w_pos * pos / 60.0)

    def reset(self, setup: Setup = None, opponent=None):
        self.setup = setup or Setup.random(self.rng, self.cfg.geometry)
        p1, p2 = place(self.setup)
        v1, v2 = self.setup.speeds()
        self.ac = (Aircraft(*p1, vc_kts=v1), Aircraft(*p2, vc_kts=v2))
        self.opp = opponent if opponent is not None else self.opp_factory()
        self.opp.reset()
        self.scorer = Scorer(ScoreConfig(round_time_s=self.cfg.max_s))
        self.g = [0, 0]
        self.adv_prev = 0.0
        self.phi_prev = None
        self.obs_b.reset()
        o1 = obs_from_raw(self.ac[0].raw_own() + self.ac[1].raw_tgt())
        self.obs_b.update(o1)
        return self.obs_b.build(o1)

    def step(self, action):
        cmd = action_to_command(action)
        if self.cfg.n_hist:
            self.obs_b.push(LEVELS[np.asarray(action)])          # same as PolicyAgent: the command just decided
        result = None
        for _ in range(DECIMATION):
            o2 = obs_from_raw(self.ac[1].raw_own() + self.ac[0].raw_tgt())
            if getattr(self.opp, "wants_truth", False):
                self.opp.observe(self.ac[1], self.ac[0], self.ref)   # scripted bots may read sim truth
            self.ac[1].apply(self.opp.act(o2))
            self.ac[0].apply(cmd)
            self.ac[0].step()
            self.ac[1].step()
            t1, t2 = self.ac[0].truth(self.ref), self.ac[1].truth(self.ref)
            self.g[0] += abs(t1.nz) > 9.0                      # |G| > 9 (organizer 09/22)
            self.g[1] += abs(t2.nz) > 9.0
            result = self.scorer.update(t1, t2)
            o1 = obs_from_raw(self.ac[0].raw_own() + self.ac[1].raw_tgt())
            self.obs_b.update(o1)
            if result is not None:
                break
        a_me = self._adv(self.scorer.tallies[0], self.g[0])
        a_him = self._adv(self.scorer.tallies[1], self.g[1])
        adv = a_me - a_him
        r = (adv - self.adv_prev) / self.cfg.s_scale
        self.adv_prev = adv
        if self.cfg.aim_scale:
            g = self.scorer.last_geom
            phi = (1.0 + math.cos(g.ta[0])) / 2.0 * min(1.0, max(0.0, 1.0 - g.range_m / 3000.0))
            if self.phi_prev is not None:
                r += self.cfg.aim_scale * (phi - self.phi_prev)
            self.phi_prev = phi
        done = result is not None
        info = {}
        if done:
            if result.reason in ("timeout", "collision", "double_kill", "double_crash"):
                won = adv > 0
                lost = adv < 0
            else:
                won, lost = result.winner == 1, result.winner == 2
            if result.reason == "collision" and self.cfg.collide == "avoid":
                won, lost = False, True
            r += self.cfg.win if won else self.cfg.loss if lost else 0.0
            info = {"reason": result.reason, "won": won, "lost": lost, "t": self.scorer.frame / 60.0,
                    "adv": adv, "att": (self.scorer.tallies[0].attack_frames, self.scorer.tallies[1].attack_frames)}
        return self.obs_b.build(o1), r, done, info
