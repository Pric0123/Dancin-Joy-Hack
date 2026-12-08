"""Altitude the supervisor's ground recovery would lose, tabulated for the policy's ground-awareness features.

The supervisor triggers on the PREDICTED BOTTOM of its recovery (alt - loss < floor), not on altitude alone. This
table lets every observation see the supervisor's boundary.

loss(V, gamma, |mu|) replays Supervisor.ground()'s recovery (react, unload and roll upright, then pull) with the same
point-mass loop as supervisor/protect.recovery_altitude_loss, at a mid-round weight and nz 3 on entry.
"""
import math

import numpy as np

from ..io.units import G0
from .model import accel_x, light_ratio

V_GRID = np.array([50.0, 70.0, 90.0, 110.0, 130.0, 160.0, 200.0, 250.0, 300.0, 350.0])
GAM_GRID = np.radians([-90.0, -75.0, -60.0, -45.0, -30.0, -20.0, -10.0, 0.0, 10.0])
MU_GRID = np.radians([0.0, 45.0, 90.0, 135.0, 180.0])

_TABLE = None


def _loss(v, gamma, mu, cfg, kcas_per_tas=0.85, nz=3.0, t_round=150.0, dt=0.05, t_max=20.0):
    from ..supervisor.protect import recovery_throttle
    from ..io.units import KT
    k_lift = cfg.k_lift * (light_ratio(t_round) if cfg.refuel_model else 1.0)
    alt0 = alt = 1500.0
    t = 0.0
    while t < t_max:
        if gamma >= 0.0 and mu < cfg.pull_within and t > cfg.t_react:
            break
        kcas = v * kcas_per_tas / KT
        if t >= cfg.t_react:
            mu = max(0.0, mu - cfg.p_rec * dt)
            pulling = mu < cfg.pull_within
            target = min(cfg.g_rec, k_lift * kcas * kcas) if pulling else cfg.nz_unload
            nz += (target - nz) * min(1.0, dt / cfg.tau_g)
        thr = recovery_throttle(gamma, kcas, cfg)
        gamma += G0 / v * (nz * math.cos(mu) - math.cos(gamma)) * dt
        if gamma < -0.5 * math.pi:
            gamma = -math.pi - gamma
            mu = math.pi - mu
        alt += v * math.sin(gamma) * dt
        v = max(50.0, v + (accel_x(alt, v, nz, thr) - G0 * math.sin(gamma)) * dt)
        t += dt
    return max(0.0, alt0 - alt)


def table():
    global _TABLE
    if _TABLE is None:
        from ..supervisor.protect import SupervisorConfig
        cfg = SupervisorConfig()
        _TABLE = np.array([[[_loss(v, g, m, cfg) for m in MU_GRID] for g in GAM_GRID] for v in V_GRID])
    return _TABLE


def loss(V, gam, mu):
    """Vectorised trilinear lookup (m). V m/s TAS, gam flight-path angle (rad), mu bank about the velocity (rad)."""
    T = table()
    v = np.clip(V, V_GRID[0], V_GRID[-1])
    g = np.clip(gam, GAM_GRID[0], GAM_GRID[-1])
    m = np.clip(np.abs((mu + math.pi) % (2 * math.pi) - math.pi), 0.0, math.pi)
    iv = np.clip(np.searchsorted(V_GRID, v) - 1, 0, len(V_GRID) - 2)
    ig = np.clip(np.searchsorted(GAM_GRID, g) - 1, 0, len(GAM_GRID) - 2)
    im = np.clip(np.searchsorted(MU_GRID, m) - 1, 0, len(MU_GRID) - 2)
    fv = (v - V_GRID[iv]) / (V_GRID[iv + 1] - V_GRID[iv])
    fg = (g - GAM_GRID[ig]) / (GAM_GRID[ig + 1] - GAM_GRID[ig])
    fm = (m - MU_GRID[im]) / (MU_GRID[im + 1] - MU_GRID[im])
    out = 0.0
    for dv, wv in ((0, 1 - fv), (1, fv)):
        for dg, wg in ((0, 1 - fg), (1, fg)):
            for dm, wm in ((0, 1 - fm), (1, fm)):
                out = out + wv * wg * wm * T[iv + dv, ig + dg, im + dm]
    return out
