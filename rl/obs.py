"""Observation vector built only from what the host sends (own full state + his position and NED velocity), plus our
own per-frame estimates (his acceleration and nose, both players' attack frames and position sums) from
dogfight.tactics.estimate.EnemyEstimator. No simulator truth: the same code runs at match time."""
import math

import numpy as np

from dogfight.geometry import body_to_ned
from dogfight.tactics.estimate import EnemyEstimator

OBS_SIZE = 50          # base features; + GROUND ground-awareness features (optional); + EXTRA (optional); + 4 per command
GROUND = 3             # ground_features(): fine altitude margin, time to impact, predicted recovery margin
EXTRA = 32             # extra_features(): fine aim, relative motion in body / LOS frames, flight-path frames,
                       # his turn, own acceleration and energy - all from the packet and our EnemyEstimator
CRASH_M = 50.0         # Aegis: below 50 m is a crash
LEGACY_MAX = 85        # size inference only for the old files (<= 8 commands); anything larger must carry obs_layout


def obs_size(n_hist=0, ground=False, extra=False):
    return OBS_SIZE + GROUND * bool(ground) + EXTRA * bool(extra) + 4 * n_hist


def ground_from_size(size):
    """Legacy files only. Sizes 53, 57, ... carry the ground block (50 + 3 + 4k); 50, 54, ... do not."""
    if int(size) > LEGACY_MAX:
        raise ValueError(f"{size} inputs: not a legacy layout - read it with layout_of(state)")
    return (int(size) - OBS_SIZE) % 4 == GROUND


def hist_from_size(size):
    if int(size) > LEGACY_MAX:
        raise ValueError(f"{size} inputs: not a legacy layout - read it with layout_of(state)")
    return (int(size) - OBS_SIZE - GROUND * ground_from_size(size)) // 4


def layout_array(n_hist, ground, extra):
    return np.array([OBS_SIZE, GROUND * bool(ground), EXTRA * bool(extra), n_hist], dtype=np.int64)


def layout_of(state):
    """(n_hist, ground, extra) of a saved policy. New files carry obs_layout = [50, 3g, 32e, n_hist] and every loader
    checks it against the normaliser size (a 105-input file read by size would silently fly hist 13)."""
    size = int(np.asarray(state["mu"]).shape[0])
    if "obs_layout" in state:
        b, g, e, h = (int(v) for v in np.asarray(state["obs_layout"]).reshape(-1))
        assert b == OBS_SIZE and g in (0, GROUND) and e in (0, EXTRA), f"unknown obs_layout {b, g, e, h}"
        assert b + g + e + 4 * h == size, f"obs_layout {b, g, e, h} does not match {size} inputs"
        return h, g > 0, e > 0
    return hist_from_size(size), ground_from_size(size), False


def ground_features(o):
    """How close the ground is, in the terms a pilot uses: margin above the crash line, seconds to impact on the
    current sink rate, and the margin left at the bottom of a recovery started now (the supervisor's recovery,
    tabulated in dogfight.tactics.recovery_table). All three are ~1 when safe and fall towards -1 / 0 near the ground."""
    from dogfight.supervisor.protect import flight_path_angle, wind_bank
    from dogfight.tactics.recovery_table import loss
    h = float(o.alt) - CRASH_M
    climb = -float(o.v_ned[2])
    tti = h / -climb if climb < -1.0 else 30.0
    lost = float(np.asarray(loss(np.array([max(float(o.vt), 50.0)]), np.array([flight_path_angle(o)]),
                                 np.array([abs(wind_bank(o))]))).reshape(-1)[0])
    return [math.tanh(h / 500.0), min(max(tti, 0.0), 30.0) / 30.0, math.tanh((h - lost) / 300.0)]


def slog(x, k=100.0):
    return np.sign(x) * np.log1p(np.abs(x) / k)


_DOWN = np.array([0.0, 0.0, 1.0])
_D = math.pi / 180.0


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v * 0.0


def _frame(x_axis):
    """x along x_axis, y horizontal, z completing (roll fixed by gravity); NED rows."""
    x = _unit(x_axis)
    y = _unit(np.cross(_DOWN, x))
    return x, y, np.cross(x, y)


def _az_el(v, fx, fy, fz):
    a, b, c = float(v @ fx), float(v @ fy), float(v @ fz)
    return math.atan2(b, a), math.atan2(-c, math.hypot(a, b))


def extra_features(o, en, a_own):
    """Extra block (32), packet + EnemyEstimator only. a_own: our NED acceleration (EMA of v_ned differences)."""
    from dogfight.io import geo
    rel = np.asarray(geo.relative_ned(o.lat, o.lon, o.alt, o.tgt_lat, o.tgt_lon, o.tgt_alt), dtype=float)
    r = max(float(np.linalg.norm(rel)), 1.0)
    u = rel / r
    C = body_to_ned(o.phi, o.theta, o.psi)
    ub = C.T @ u
    vo = np.asarray(o.v_ned, dtype=float)
    vt = np.asarray(o.tgt_v_ned, dtype=float)
    vrel = vt - vo
    pqr = np.asarray(o.pqr, dtype=float)
    ta = math.acos(max(-1.0, min(1.0, float(ub[0]))))
    # A: fine aim + gun-window edges
    A = [math.tanh(math.atan2(ub[1], ub[0]) / (3 * _D)),
         math.tanh(math.atan2(-ub[2], math.hypot(ub[0], ub[1])) / (3 * _D)),
         math.tanh((1 * _D - ta) / (1 * _D)), math.tanh((r - 152.4) / 300.0), math.tanh((914.4 - r) / 300.0)]
    # B: relative motion in body / LOS frames, LOS rate, tracking-rate error
    lx, ly, lz = _frame(u)
    w_b = C.T @ (np.cross(u, vrel) / r)
    B = [*(C.T @ vt / 300.0), *(C.T @ vrel / 300.0), float(vrel @ ly) / 300.0, float(vrel @ lz) / 300.0,
         math.tanh(w_b[1] / 0.3), math.tanh(w_b[2] / 0.3),
         math.tanh((w_b[1] - pqr[1]) / 0.1), math.tanh((w_b[2] - pqr[2]) / 0.1)]
    # C: gravity in body, LOS in our velocity frame, us in his velocity frame
    los_v = _az_el(u, *_frame(vo))
    me_h = _az_el(-u, *_frame(vt))
    Cb = [math.sin(o.phi) * math.cos(o.theta), math.cos(o.phi) * math.cos(o.theta),
          math.tanh(los_v[0] / (10 * _D)), math.tanh(los_v[1] / (10 * _D)),
          math.tanh(me_h[0] / (10 * _D)), math.tanh(me_h[1] / (10 * _D))]
    # D: his flight-path turn rate in the LOS frame; how hard he pulls toward us
    at = np.asarray(en.accel, dtype=float)
    wt = np.cross(vt, at) / max(float(vt @ vt), 1.0)
    vth = _unit(vt)
    d_us = _unit(-u - float(-u @ vth) * vth)
    lift = np.asarray(en.lift_dir, dtype=float)
    k = math.tanh(en.n / 3.0)
    if float(np.linalg.norm(lift)) > 1e-6 and float(np.linalg.norm(d_us)) > 1e-6:
        ang = math.atan2(float(np.cross(vth, lift) @ d_us), float(lift @ d_us))
        pull = [k * math.cos(ang), k * math.sin(ang)]
    else:
        pull = [0.0, 0.0]
    Dd = [math.tanh(float(wt @ lx) / 0.3), math.tanh(float(wt @ ly) / 0.3), math.tanh(float(wt @ lz) / 0.3), *pull]
    # E: own acceleration in body, energy-height difference
    e_o = o.alt + float(vo @ vo) / (2 * 9.81)
    e_t = o.tgt_alt + float(vt @ vt) / (2 * 9.81)
    x = (e_t - e_o) / 1000.0
    E = [*(C.T @ np.asarray(a_own, dtype=float) / 90.0), x / (1.0 + abs(x))]
    out = A + B + Cb + Dd + E
    assert len(out) == EXTRA
    return out


class ObsBuilder:
    def __init__(self, n_hist=0, ground=False, extra=False):
        self.est = EnemyEstimator()
        self.n_hist = n_hist
        self.ground = ground
        self.extra = extra

    def reset(self):
        self.est.reset()
        self.over_g = 0
        self.frames = 0
        self.last = None
        self.hist = np.zeros((self.n_hist, 4), dtype=np.float32)
        self.vo_prev = None                                  # own acceleration (extra block): EMA of v_ned differences
        self.a_own = np.zeros(3)

    def push(self, raw):
        """The command just decided, raw levels [-1, 1]^4 (throttle level, not 0..1); newest first."""
        if self.n_hist:
            self.hist = np.roll(self.hist, 1, axis=0)
            self.hist[0] = raw

    def update(self, o):
        """Every frame (60 Hz) with the host packet."""
        self.last = self.est.update(o)
        self.over_g += o.nz > 9.0
        self.frames += 1
        if self.extra:
            v = np.asarray(o.v_ned, dtype=float)
            if self.vo_prev is not None:
                self.a_own += ((v - self.vo_prev) * 60.0 - self.a_own) * min(1.0, (1.0 / 60.0) / 0.1)
            self.vo_prev = v

    def build(self, o):
        en, e = self.last if self.last is not None else self.est.update(o)
        t = self.est.tracker
        from dogfight.io import geo
        rel = geo.relative_ned(o.lat, o.lon, o.alt, o.tgt_lat, o.tgt_lon, o.tgt_alt)
        r = float(np.linalg.norm(rel))
        u = rel / max(r, 1e-6)
        c_bn = body_to_ned(o.phi, o.theta, o.psi)
        u_b = c_bn.T @ u
        v_o = np.asarray(o.v_ned, dtype=float)
        v_t = np.asarray(o.tgt_v_ned, dtype=float)
        closure = -float((v_t - v_o) @ u)
        tleft = max(0.0, 300.0 - self.frames / 60.0)
        x = np.array([
            math.sin(o.phi), math.cos(o.phi), math.sin(o.theta), math.cos(o.theta), math.sin(o.psi), math.cos(o.psi),
            o.vt / 300.0, o.vc / 250.0, o.alt / 5000.0, *(v_o / 300.0), *(np.asarray(o.pqr) / 2.0),
            o.nz / 9.0, o.alpha / 0.5, o.beta / 0.2,
            *slog(rel), r / 3000.0, min(r, 1000.0) / 1000.0, closure / 300.0,
            math.sin(e.ta_own), math.cos(e.ta_own), *u_b, math.exp(-(math.degrees(e.ta_own) / 3.0) ** 2),
            math.sin(e.aa_own), math.cos(e.aa_own), math.sin(e.ta_enemy), math.cos(e.ta_enemy),
            math.sin(e.aa_enemy), math.cos(e.aa_enemy),
            *(v_t / 300.0), float(np.linalg.norm(v_t)) / 300.0, *(en.accel / 90.0), en.n / 9.0,
            (o.tgt_alt - o.alt) / 2000.0,
            t.att_own / 180.0, t.att_enemy / 180.0, tleft / 300.0,
            math.tanh((t.pos_own - t.pos_enemy) / 3000.0), self.over_g / 600.0,
        ], dtype=np.float32)
        if self.ground:
            x = np.concatenate([x, np.asarray(ground_features(o), dtype=np.float32)])
        if self.extra:
            x = np.concatenate([x, np.asarray(extra_features(o, en, self.a_own), dtype=np.float32)])
        return np.concatenate([x, self.hist.reshape(-1)]) if self.n_hist else x
