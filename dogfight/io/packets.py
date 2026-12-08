"""Host <-> player UDP packets (official interface, rules tables 1/2).

OBS: 26 little-endian doubles (208 bytes), imperial units as JSBSim names them.
CMD: 5 little-endian floats + b"PLAYER_CMD" (30 bytes).
Decode straight from the raw doubles — never round through float32 (lon resolution drops to ~0.8 m).
"""
import math
import struct
from dataclasses import dataclass

import numpy as np

from .units import DEG, FT

OBS_FMT = "<26d"
OBS_SIZE = struct.calcsize(OBS_FMT)  # 208
CMD_FMT = "<5f10s"
CMD_SIZE = struct.calcsize(CMD_FMT)  # 30
CMD_TAIL = b"PLAYER_CMD"

OBS_FIELDS = (
    "position/lat-gc-deg", "position/long-gc-deg", "position/h-sl-ft",
    "attitude/phi-deg", "attitude/theta-deg", "attitude/psi-deg",
    "velocities/v-north-fps", "velocities/v-east-fps", "velocities/v-down-fps",
    "velocities/p-rad_sec", "velocities/q-rad_sec", "velocities/r-rad_sec",
    "velocities/vc-fps", "velocities/vt-fps", "accelerations/n-pilot-z-norm",
    "velocities/u-fps", "velocities/v-fps", "velocities/w-fps",
    "aero/alpha-deg", "aero/beta-deg",
    "target/position/lat-gc-deg", "target/position/long-gc-deg", "target/position/h-sl-ft",
    "target/velocities/v-north-fps", "target/velocities/v-east-fps", "target/velocities/v-down-fps",
)

STATE_NOT_READY, STATE_INITIALIZED, STATE_READY = 0, 1, 2


@dataclass(frozen=True)
class Obs:
    """One host frame in SI units (m, m/s, rad, rad/s). nz is in G, positive = pilot pushed into seat."""
    lat: float
    lon: float
    alt: float
    phi: float
    theta: float
    psi: float
    v_ned: np.ndarray
    pqr: np.ndarray
    vc: float
    vt: float
    nz: float
    uvw: np.ndarray
    alpha: float
    beta: float
    tgt_lat: float
    tgt_lon: float
    tgt_alt: float
    tgt_v_ned: np.ndarray


@dataclass(frozen=True)
class Command:
    aileron: float = 0.0
    elevator: float = 0.0   # negative = nose up (JSBSim convention)
    rudder: float = 0.0
    throttle: float = 0.8

    def finite(self):
        return all(math.isfinite(x) for x in (self.aileron, self.elevator, self.rudder, self.throttle))

    def clipped(self):
        # min/max pass NaN through (min(max(nan, -1), 1) is nan): non-finite channels become neutral, never sent
        c = lambda x, lo, hi, neutral: float(min(max(x, lo), hi)) if math.isfinite(x) else neutral
        return Command(c(self.aileron, -1, 1, 0.0), c(self.elevator, -1, 1, 0.0),
                       c(self.rudder, -1, 1, 0.0), c(self.throttle, 0, 1, 1.0))


def obs_from_raw(r):
    """r: sequence of 26 floats in host units."""
    return Obs(
        lat=r[0] * DEG, lon=r[1] * DEG, alt=r[2] * FT,
        phi=r[3] * DEG, theta=r[4] * DEG, psi=r[5] * DEG,
        v_ned=np.array(r[6:9]) * FT, pqr=np.array(r[9:12], dtype=float),
        vc=r[12] * FT, vt=r[13] * FT, nz=float(r[14]),
        uvw=np.array(r[15:18]) * FT, alpha=r[18] * DEG, beta=r[19] * DEG,
        tgt_lat=r[20] * DEG, tgt_lon=r[21] * DEG, tgt_alt=r[22] * FT,
        tgt_v_ned=np.array(r[23:26]) * FT,
    )


def decode_obs(data: bytes):
    """Returns Obs, or None for a packet of the wrong size (host packets are always 208 bytes)."""
    if len(data) != OBS_SIZE:
        return None
    return obs_from_raw(struct.unpack(OBS_FMT, data))


def encode_obs(raw):
    return struct.pack(OBS_FMT, *raw)


def encode_cmd(cmd: Command, state: int) -> bytes:
    c = cmd.clipped()
    return struct.pack(CMD_FMT, c.aileron, c.elevator, c.rudder, c.throttle, float(state), CMD_TAIL)


def decode_cmd(data: bytes):
    """Returns (Command, state) or None. Used by tests and our own host emulator."""
    if len(data) != CMD_SIZE:
        return None
    a, e, r, t, s, tail = struct.unpack(CMD_FMT, data)
    if tail != CMD_TAIL:
        return None
    return Command(a, e, r, t), int(round(s))
