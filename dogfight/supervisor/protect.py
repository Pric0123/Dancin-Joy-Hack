"""Supervisor: vetoes the guidance/tactics output when the aircraft is about to lose the round on its own.

Scope is the HARD constraints only (rules table 3): a crash (< 50 m) loses the round outright. Collision is
NOT here: by rule it is decided on the advantage score, so whether to avoid one is a tactical,
score-dependent decision and lives in the tactical layer.

Priority (highest first):
  1. ground - predicted recovery bottoms out below the floor -> roll upright, pull, recovery throttle.
  2. energy - below vc_min: full throttle and unload; nose-high, bank so the nose falls through.
              (Departure at ~0 KCAS after a vertical pull at low energy is how fights reached the ground.)
  3. limits - pitch-rate clamp keeping nz inside [g_min, g_max] and alpha below alpha_max (applied by the
              caller via q_limits).

Ground prediction integrates the recovery we actually fly, with the same rules as execution: react for
t_react on the current lift vector, roll the lift toward 'up' about the velocity (wind-axis bank, not the
Euler roll angle) at p_rec, pull once within 75 deg of up or at once in a steep dive, G building with lag
tau_g to the lift-limited value (k_lift * KCAS^2, capped g_rec), and speed from the fitted thrust/drag model
(dogfight/tactics/model.py) at the recovery throttle. An earlier version assumed idle while executing
full afterburner below 400 KCAS; in vertical dives that under-predicted the loss by >20% and crashed
5/20 self-play rounds. tools/ground_calib.py checks the prediction against recoveries forced from
states sampled out of real fights.
"""
import math
from dataclasses import dataclass

import numpy as np

from ..geometry import body_to_ned
from ..io.units import G0, KT
from ..tactics.model import accel_x, light_ratio


@dataclass
class SupervisorConfig:
    floor_m: float = 250.0       # crash is < 50 m; the predicted bottom of every recovery stays above this
    release_m: float = 450.0     # leave ground mode once climbing and the prediction clears this
    g_rec: float = 6.0           # pull assumed in the prediction (cap)
    g_pull: float = 9.0          # pull commanded in recovery (caller's g_max clamp still applies)
    p_rec: float = 1.2           # rad/s roll rate assumed in the prediction. Measured at the trigger boundary
                                 # (inverted split-S, ~300 KCAS, loaded to 15 deg alpha): 141 deg in 3 s incl.
                                 # unloading; 2.0 came from unloaded static starts and was optimistic
    t_react: float = 0.5         # s of latency + rate limits + G build-up (~65% of peak at 0.5 s)
    k_lift: float = 3.6e-5       # available G per KCAS^2 at the START weight (4e-5 measured on fresh starts);
                                 # scaled by W0/W(t) since the jet gains up to 48% weight during a round
    pull_within: float = math.radians(75.0)   # pull once the lift vector is this close to upright;
                                              # until then UNLOAD to nz_unload so the roll is fast
    nz_unload: float = 0.5
    tau_g: float = 0.9           # s, G onset/offset. From an unloaded state at ~350 KCAS: 0 -> 4.7 G in ~2.5 s
                                 # (63% at ~1.2 s); static full-aft starts gave ~0.5 s
    idle_gamma: float = math.radians(-15.0)   # recovery throttle: idle when diving steeper than this ...
    idle_kcas: float = 250.0                  # ... and faster than this; otherwise full
    refuel_model: bool = True    # host refuels like the official env (weight +48% by ~105 s). Set from the host
                                 # probe (tests T7/T8). An online weight estimate from own alpha/Nz was tried and
                                 # rejected: -38..-56% error mid-round (lift depends on Mach, LEF/TEF, FBW surfaces).
    vc_min: float = 180.0 * KT   # energy veto engages below this ...
    vc_release: float = 240.0 * KT  # ... and releases above this
    gamma_accel: float = math.radians(-10.0)  # energy recovery flies this flight path (accelerating)
    # 'kcas': engage below vc_min whatever the attitude (v7). 'departure': engage only where the jet is really
    # heading for a departure -- below vc_floor, or below vc_climb while climbing steeper than gamma_gate --
    # and release above vc_free once the flight path is below gamma_free (keeps the jet pulling in slow fights).
    energy_gate: str = "kcas"
    # oblique recovery: with margin above feint_margin_m, recover banked feint_bank toward his side (a climbing
    # break into him) instead of wings level, so a recovery does not hand him our six. Below feint_margin_m the
    # recovery is the calibrated wings-level pull.
    feint: bool = False
    feint_bank: float = math.radians(45.0)
    feint_margin_m: float = 130.0
    vc_floor: float = 100.0 * KT
    vc_climb: float = 150.0 * KT
    gamma_gate: float = math.radians(15.0)
    vc_free: float = 160.0 * KT
    gamma_free: float = math.radians(10.0)
    k_gamma: float = 0.5         # 1/s, flight-path loop gain in energy recovery


@dataclass
class Veto:
    mode: str                    # 'ground' | 'energy'
    p_cmd: float
    q_cmd: float
    throttle: float


def flight_path_angle(o):
    v = max(o.vt, 1.0)
    return math.asin(max(-1.0, min(1.0, -o.v_ned[2] / v)))


def recovery_throttle(gamma, kcas, cfg: SupervisorConfig):
    return 0.0 if gamma < cfg.idle_gamma and kcas > cfg.idle_kcas else 1.0


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def wind_bank(o):
    """Bank of the lift vector about the velocity vector, measured from 'up' (signed, + = lift to the right).

    The Euler roll angle is meaningless near the vertical: at gamma -70 deg an Euler phi of 155 deg does not
    mean 'inverted', and rolling 'upright' first wasted ~2 s and ~360 m in a crash we traced. With the
    velocity near vertical any lift direction pulls the flight path out of the dive, which this captures:
    the up-perpendicular component shrinks to cos(gamma) and mu becomes irrelevant.
    """
    v = np.asarray(o.v_ned, dtype=float)
    vh = v / max(float(np.linalg.norm(v)), 1e-6)
    up = np.array([0.0, 0.0, -1.0])
    up_p = up - (up @ vh) * vh
    if float(np.linalg.norm(up_p)) < 1e-3:
        return 0.0
    up_p /= np.linalg.norm(up_p)
    lift = -body_to_ned(o.phi, o.theta, o.psi)[:, 2]
    lift = lift - (lift @ vh) * vh
    right = np.cross(vh, up_p)
    return math.atan2(float(lift @ right), float(lift @ up_p))


def recovery_altitude_loss(o, cfg: SupervisorConfig, dt=0.05, t_max=20.0, t_round=300.0):
    """Altitude lost (m, >= 0) before the flight path is level and upright, flying the recovery from now.

    Vertical-plane point mass in wind axes: gamma, airspeed, and mu (bank of the lift about the velocity).
    Mirrors Supervisor.ground(): react t_react on the current lift, then unload to nz_unload and roll mu -> 0
    at p_rec, pulling once |mu| < pull_within, G following its target with lag tau_g (lift-limited value).
    Passing through the vertical (gamma < -90 deg) is handled by reflecting gamma and mu.
    (A version that pulled through while rolling in steep dives crashed: at 13-18 deg alpha the roll took
    4.5 s instead of ~1.5-2 s unloaded, measured from inverted 220-400 KCAS starts.)
    """
    v = max(o.vt, 50.0)
    kcas_per_tas = o.vc / v / KT             # held constant over the recovery
    k_lift = cfg.k_lift * (light_ratio(t_round) if cfg.refuel_model else 1.0)
    gamma = flight_path_angle(o)
    mu = abs(wind_bank(o))
    nz = o.nz
    alt = o.alt
    t = 0.0
    while t < t_max:
        if gamma >= 0.0 and mu < cfg.pull_within and t > cfg.t_react:
            break
        kcas = v * kcas_per_tas
        if t >= cfg.t_react:
            mu = max(0.0, mu - cfg.p_rec * dt)
            pulling = mu < cfg.pull_within
            target = min(cfg.g_rec, k_lift * kcas * kcas) if pulling else cfg.nz_unload
            nz += (target - nz) * min(1.0, dt / cfg.tau_g)
        thr = recovery_throttle(gamma, kcas, cfg)
        gamma += G0 / v * (nz * math.cos(mu) - math.cos(gamma)) * dt
        if gamma < -0.5 * math.pi:          # through the vertical: heading flips, lift now points 'up'-ish
            gamma = -math.pi - gamma
            mu = math.pi - mu
        alt += v * math.sin(gamma) * dt
        v = max(50.0, v + (accel_x(alt, v, nz, thr) - G0 * math.sin(gamma)) * dt)
        t += dt
    return max(0.0, o.alt - alt)


class Supervisor:
    def __init__(self, cfg: SupervisorConfig = None):
        self.cfg = cfg or SupervisorConfig()
        self.mode = None
        self.force_ground = False    # calibration only: fly the recovery now, regardless of the margin
        self.t_round = 300.0         # seconds since the round started (set by the pilot); default = heaviest

    def reset(self):
        self.mode = None
        self.t_round = 300.0

    def ground(self, o, rel=None):
        c = self.cfg
        margin = None
        if not self.force_ground:
            margin = o.alt - recovery_altitude_loss(o, c, t_round=self.t_round)
            if self.mode == "ground":
                # hysteresis: stay until climbing with margin to spare
                if flight_path_angle(o) > math.radians(3.0) and margin > c.release_m:
                    return None
            elif margin > c.floor_m:
                return None
        mu = wind_bank(o)
        gamma = flight_path_angle(o)
        mu_t = 0.0
        if c.feint and rel is not None and margin is not None and margin > c.feint_margin_m:
            vn, ve = float(o.v_ned[0]), float(o.v_ned[1])
            side = float(rel.r_ned[1]) * vn - float(rel.r_ned[0]) * ve      # > 0: he is to our right
            mu_t = math.copysign(c.feint_bank, side)
        dmu = math.atan2(math.sin(mu_t - mu), math.cos(mu_t - mu))
        p = max(-3.0, min(3.0, 3.0 * dmu))
        v = max(o.vt, 50.0)
        if abs(dmu) < c.pull_within:
            q = (c.g_pull - 1.0) * G0 / v
        else:
            # unload: hold nz near nz_unload so alpha drops and the roll is fast
            q = ((c.nz_unload - math.cos(o.theta) * math.cos(o.phi)) + 0.5 * (c.nz_unload - o.nz)) * G0 / v
        thr = recovery_throttle(gamma, o.vc / KT, c)
        return Veto("ground", p, q, thr)

    def energy(self, o):
        """Below vc_min: get speed back. Very nose-high: bank ~90 deg and unload so the nose slices to the
        horizon. Otherwise wings level and fly the flight path to gamma_accel (below the horizon) at low G.
        (First version held 1 G wings level: in a 20 deg climb that keeps gamma rising, so the jet never
        reached vc_release - one round sat 100 s in this mode while the opponent closed from dead six.)"""
        c = self.cfg
        gamma = flight_path_angle(o)
        if c.energy_gate == "departure":
            if self.mode == "energy":
                if o.vc > c.vc_free and gamma < c.gamma_free:
                    return None
            elif not (o.vc < c.vc_floor or (o.vc < c.vc_climb and gamma > c.gamma_gate)):
                return None
        elif o.vc > (c.vc_release if self.mode == "energy" else c.vc_min):
            return None
        mu = wind_bank(o)
        v = max(o.vt, 30.0)
        if gamma > math.radians(30.0):
            mu_t = math.copysign(math.radians(90.0), mu if abs(mu) > 0.05 else 1.0)
            nz_t = 0.5
        else:
            mu_t = 0.0
            nz_t = math.cos(gamma) + v / G0 * c.k_gamma * (c.gamma_accel - gamma)
            nz_t = max(0.0, min(2.0, nz_t))
        p = max(-2.0, min(2.0, 2.0 * (mu_t - mu)))
        q = ((nz_t - math.cos(o.theta) * math.cos(o.phi)) + 0.5 * (nz_t - o.nz)) * G0 / v
        return Veto("energy", p, max(-0.3, min(0.3, q)), 1.0)

    def __call__(self, o, rel=None):
        v = self.ground(o, rel)
        if v is None:
            v = self.energy(o)
        self.mode = v.mode if v else None
        return v
