"""Point-mass (3-DOF) prediction model of the F-16 flown through our inner loop.

Used for short-horizon lookahead (maneuver evaluation). State is wind-axis: position (NED), true
airspeed V, flight-path angle gamma, heading chi, bank mu, load factor n. Commands are the tactical
interface: bank, load factor, throttle. Thrust/drag coefficients are fitted to JSBSim data
(tools/fit_pointmass.py); available G uses the measured lift limit ~k_lift * KCAS^2.
"""
import math
from dataclasses import dataclass, replace

from ..io.units import G0, KT

RHO0 = 1.225

# Gross weight. The match host locks the tanks full before every step (tournament host): constant
# 30,584 lb (FUEL_LOCK). A refuelling sim (propulsion/refuel=1, FUEL_LOCK = False) instead: 20,630 lb at
# t=0, about +88..99 lb/s, capped at 30,584 lb from ~105 s on (pip jsbsim 1.3.1, any throttle 0.3-1.0).
# Lift-limited G, corner speed and the estimator's alpha model all scale with it.
W0_LBS = 20630.0
W_MAX_LBS = 30584.0
W_RATE_LBS_S = 95.0
FUEL_LOCK = True


def weight_lbs(t_round_s):
    if FUEL_LOCK:
        return W_MAX_LBS
    return min(W_MAX_LBS, W0_LBS + W_RATE_LBS_S * max(0.0, t_round_s))


# Median nz over 0.5-3 s of a full-aft-stick pull from level flight, 15,000 ft, official f16.xml, no aileron
# (tools/pull_compare.py, results/2026-10-04/flaperon/pull_compare.txt). The FBW, not CLmax, caps it: alpha is
# only 10-20 deg at full stick. Light = 20,630 lb (round start), heavy = 30,584 lb (refuelled, ~105 s).
G_TABLE_KCAS = (200.0, 250.0, 300.0, 350.0, 400.0, 450.0)
G_TABLE_LIGHT = (2.7, 3.7, 4.6, 5.8, 7.0, 7.0)
G_TABLE_HEAVY = (2.1, 2.8, 3.7, 4.7, 5.8, 6.1)


def n_available_table(kcas, t_round_s):
    """Measured instantaneous available G (array-friendly). Below 200 KCAS it scales with KCAS^2 from the
    200 KCAS value; above 450 it is held (FBW-limited, not extrapolated)."""
    import numpy as np
    k = np.asarray(kcas, dtype=float)
    frac = (weight_lbs(t_round_s) - W0_LBS) / (W_MAX_LBS - W0_LBS)
    tab = np.array(G_TABLE_LIGHT) * (1.0 - frac) + np.array(G_TABLE_HEAVY) * frac
    hi = np.interp(np.clip(k, G_TABLE_KCAS[0], G_TABLE_KCAS[-1]), G_TABLE_KCAS, tab)
    lo = tab[0] * (np.maximum(k, 1.0) / G_TABLE_KCAS[0]) ** 2
    return np.where(k < G_TABLE_KCAS[0], lo, hi)


def light_ratio(t_round_s):
    """W0 / W(t): multiply lift-limited quantities measured on fresh (light) starts by this."""
    return W0_LBS / weight_lbs(t_round_s)


def isa_density(h_m):
    """ISA troposphere density (kg/m^3), valid to 11 km."""
    t = 288.15 - 0.0065 * max(0.0, min(h_m, 11000.0))
    return RHO0 * (t / 288.15) ** 4.2559


@dataclass
class ModelParams:
    # a_x = dV/dt + g sin(gamma) = sigma*(t1*thr + t2*thr^2 + t3*thr^3 + t0) - cd*rhoV2 - ci*n^2/rhoV2
    t0: float = 0.0
    t1: float = 0.0
    t2: float = 0.0
    t3: float = 0.0
    cd: float = 0.0
    ci: float = 0.0
    k_lift: float = 4.0e-5      # G per KCAS^2
    n_max: float = 9.0
    n_min: float = -2.0
    tau_n: float = 0.35         # s, load factor lag through the inner loop + FBW
    k_mu: float = 3.0           # 1/s, bank-angle loop
    p_max: float = 2.5          # rad/s, bank rate limit


# tools/fit_pointmass.py --flights 40 --seed 0: 105k frames, a_x rms 1.93 m/s^2 (signal sd 4.70),
# best engine lag 0 s. Held-out 3 s maneuvers, position error median/p90: 1 s 8.5/16 m, 2 s 31/63 m,
# 3 s 58/144 m (constant-acceleration baseline: 7.4/12, 42/72, 109/202 m). Good enough to rank
# maneuvers at engagement ranges (distance-factor bands 150/500/1500 m); not for aiming (1 deg = 9 m at 500 m).
FITTED = ModelParams(t0=-0.5484, t1=3.51, t2=34.08, t3=-22.72, cd=8.849e-05, ci=9565.0)


@dataclass
class PMState:
    n_: float      # north, m
    e: float
    d: float       # down, m (altitude = -d)
    v: float       # TAS m/s
    gamma: float
    chi: float
    mu: float
    nz: float

    @property
    def alt(self):
        return -self.d

    def kcas(self):
        return self.v * math.sqrt(isa_density(self.alt) / RHO0) / KT


def from_obs(o, pos_ned=(0.0, 0.0, None)):
    """Point-mass state from our own Obs. pos_ned: position in the caller's frame (d defaults to -alt)."""
    v = max(o.vt, 1.0)
    vn, ve, vd = (float(x) for x in o.v_ned)
    gamma = math.asin(max(-1.0, min(1.0, -vd / v)))
    chi = math.atan2(ve, vn)
    d = -o.alt if pos_ned[2] is None else pos_ned[2]
    return PMState(pos_ned[0], pos_ned[1], d, v, gamma, chi, o.phi, o.nz)


def n_available(st: PMState, prm: ModelParams):
    k = st.kcas()
    return min(prm.n_max, prm.k_lift * k * k)


def accel_x(alt_m, v, nz, thr, prm: ModelParams = FITTED):
    """Fitted along-path acceleration excluding gravity: (T - D) / m, m/s^2."""
    rho = isa_density(alt_m)
    rv2 = max(rho * v * v, 1.0)
    return (rho / RHO0) * (prm.t0 + thr * (prm.t1 + thr * (prm.t2 + thr * prm.t3))) \
        - prm.cd * rv2 - prm.ci * nz * nz / rv2


def step(st: PMState, mu_cmd, n_cmd, thr, dt, prm: ModelParams = FITTED):
    """Advance one step (explicit Euler; dt <= 0.1 s)."""
    dmu = (mu_cmd - st.mu + math.pi) % (2.0 * math.pi) - math.pi
    mu = st.mu + max(-prm.p_max, min(prm.p_max, prm.k_mu * dmu)) * dt
    n_t = max(prm.n_min, min(n_cmd, n_available(st, prm)))
    nz = st.nz + (n_t - st.nz) * min(1.0, dt / prm.tau_n)
    ax = accel_x(st.alt, st.v, nz, thr, prm)
    cg, sg = math.cos(st.gamma), math.sin(st.gamma)
    v = max(30.0, st.v + (ax - G0 * sg) * dt)
    gamma = st.gamma + G0 / st.v * (nz * math.cos(mu) - cg) * dt
    gamma = max(-1.55, min(1.55, gamma))
    chi = st.chi + G0 * nz * math.sin(mu) / (st.v * max(cg, 0.05)) * dt
    return PMState(st.n_ + st.v * cg * math.cos(st.chi) * dt,
                   st.e + st.v * cg * math.sin(st.chi) * dt,
                   st.d - st.v * sg * dt,
                   v, gamma, chi, mu, nz)


def rollout(st: PMState, policy, t_s, dt=0.05, prm: ModelParams = FITTED):
    """policy(state, t) -> (mu_cmd, n_cmd, thr). Returns the list of states (len = t_s/dt + 1)."""
    out = [st]
    t = 0.0
    while t < t_s - 1e-9:
        st = step(st, *policy(st, t), dt, prm)
        out.append(st)
        t += dt
    return out


__all__ = ["ModelParams", "FITTED", "PMState", "from_obs", "step", "rollout", "n_available",
           "accel_x", "isa_density", "replace"]
