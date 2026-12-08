"""Opponent state estimation (layer 2 of the stack) and a running estimate of BOTH sides' advantage score.

The host gives the enemy's position and NED velocity only. From the velocity history:
  a        = dv/dt                               (filtered finite difference)
  a_aero   = a - g                               (specific force; NED, g = +9.81 down)
  n        = |a_aero| / g                        (load factor)
  lift dir = a_aero minus its along-velocity part (thrust/drag), normalised
  nose     ~ v_hat rotated toward the lift direction by alpha, alpha ~ K_ALPHA * n / (rho V^2)
The alpha model is fitted on our own aircraft (same type): rms 3.7 deg overall, 2.4 deg below 5 deg alpha,
7 deg above 15 deg. Good enough for P_t and threat assessment ("is his nose within ~10 deg of me");
NOT good enough to tell whether he is inside the 1 deg attack cone.

With the enemy nose estimated, both players' TA, AA and P_t are computable from our side, so we can track
an estimate of sum(P_t) and attack time for both - the quantities that decide every non-kill ending.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from ..geometry import angle_between, nose_vector
from ..io import geo
from ..io.units import G0
from ..score.rules import ScoreConfig, angle_norm, distance_factor
from .model import isa_density, light_ratio

K_ALPHA = 1410.6          # alpha[rad] ~ K_ALPHA * n / (rho V^2)   (fit: 32k frames, 16 random 40 s flights)
K_ALPHA_W_LBS = 22600.0   # mean gross weight of that fit; alpha scales with weight (refuel grows it 48%)
DT = 1.0 / 60.0
GRAV = np.array([0.0, 0.0, G0])
W0_FOR_ALPHA = 20630.0    # == model.W0_LBS; weight at t = W0 / light_ratio(t)


@dataclass
class EnemyEstimate:
    accel: np.ndarray        # NED, m/s^2
    n: float                 # load factor estimate
    lift_dir: np.ndarray     # unit, NED (zero vector when unloaded)
    nose: np.ndarray         # unit, NED
    alpha: float             # rad


@dataclass
class Engagement:
    range_m: float
    ta_own: float            # our nose to LOS (rad)
    aa_own: float            # off his tail, seen from him (rad); small = we are behind him
    ta_enemy: float          # his (estimated) nose to us
    aa_enemy: float          # off our tail
    p_own: float
    p_enemy: float
    own_attacking: bool
    enemy_attacking: bool    # with his nose estimated (threshold cone_half + alpha error margin)


@dataclass
class AdvantageTracker:
    """Running estimate of both players' sum(P_t) and attack frames."""
    cfg: ScoreConfig = field(default_factory=ScoreConfig)
    pos_own: float = 0.0
    pos_enemy: float = 0.0
    att_own: int = 0
    att_enemy: int = 0

    def add(self, e: Engagement):
        self.pos_own += e.p_own
        self.pos_enemy += e.p_enemy
        self.att_own += e.own_attacking
        self.att_enemy += e.enemy_attacking

    def s_adv(self):
        c = self.cfg
        k = 1.0 if c.pos_sum == "frame" else DT
        return (c.w_time * self.att_own * DT + c.w_pos * k * self.pos_own,
                c.w_time * self.att_enemy * DT + c.w_pos * k * self.pos_enemy)

    def lead(self):
        own, enemy = self.s_adv()
        return own - enemy


class EnemyEstimator:
    def __init__(self, tau=0.1, threat_margin_deg=4.0, cfg: ScoreConfig = None):
        self.tau, self.margin = tau, math.radians(threat_margin_deg)
        self.cfg = cfg or ScoreConfig()
        self.reset()

    def reset(self):
        self.v_prev = None
        self.a = np.zeros(3)
        self.tracker = AdvantageTracker(self.cfg)
        self.started = False
        self.start_pos = None
        self.frames = 0

    def _enemy(self, o, rho):
        v = np.asarray(o.tgt_v_ned, dtype=float)
        if self.v_prev is not None:
            raw = (v - self.v_prev) / DT
            k = min(1.0, DT / self.tau)
            self.a = self.a + (raw - self.a) * k
        self.v_prev = v
        speed = float(np.linalg.norm(v))
        v_hat = v / max(speed, 1e-6)
        f = self.a - GRAV
        f_perp = f - (f @ v_hat) * v_hat
        n = float(np.linalg.norm(f)) / G0
        lp = float(np.linalg.norm(f_perp))
        lift = f_perp / lp if lp > 1e-3 else np.zeros(3)
        w_scale = (W0_FOR_ALPHA / light_ratio(self.frames / 60.0)) / K_ALPHA_W_LBS
        alpha = min(math.radians(30.0),
                    K_ALPHA * w_scale * float(np.linalg.norm(f_perp)) / G0 / max(rho * speed * speed, 1.0))
        nose = math.cos(alpha) * v_hat + math.sin(alpha) * lift
        return EnemyEstimate(self.a.copy(), n, lift, nose / max(np.linalg.norm(nose), 1e-9), alpha)

    def update(self, o):
        """Call once per frame with the raw Obs. Returns (EnemyEstimate, Engagement)."""
        rho = isa_density(o.tgt_alt)
        en = self._enemy(o, rho)
        los = geo.relative_ned(o.lat, o.lon, o.alt, o.tgt_lat, o.tgt_lon, o.tgt_alt)
        r = float(np.linalg.norm(los))
        own_nose = nose_vector(o.phi, o.theta, o.psi)
        ta_o = angle_between(own_nose, los)
        aa_o = angle_between(en.nose, los)            # his tail vs him->us
        ta_e = angle_between(en.nose, -los)
        aa_e = angle_between(own_nose, -los)
        df = distance_factor(r)
        c = self.cfg
        in_window = c.min_range_m <= r <= c.max_range_m
        cone = math.radians(c.cone_half_deg)
        e = Engagement(r, ta_o, aa_o, ta_e, aa_e,
                       angle_norm(ta_o) * df + angle_norm(aa_o) * df,
                       angle_norm(ta_e) * df + angle_norm(aa_e) * df,
                       in_window and ta_o <= cone, in_window and ta_e <= cone + self.margin)
        # rules, participant note 2: accumulate only once the position has started to change
        if self.start_pos is None:
            self.start_pos = (o.lat, o.lon)
        elif not self.started and (o.lat, o.lon) != self.start_pos:
            self.started = True
        if self.started:
            self.frames += 1
            self.tracker.add(e)
        return en, e

