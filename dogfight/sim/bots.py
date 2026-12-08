"""Deterministic scripted opponents. They see only the Obs a real player gets.

The roll/G controller here is deliberately crude; it exists so opponents can fly. Our own agent's
inner loop lives in dogfight/control.
"""
import math
import random

import numpy as np

from ..geometry import body_to_ned, wrap_pi
from ..io import geo
from ..io.packets import Command, Obs
from ..io.units import KT

DT = 1.0 / 60.0
P_FULL = 1.0 / 0.31821  # rad/s roll rate at full aileron (f16.xml roll-rate-norm gain)


def rel_target_ned(o: Obs):
    return geo.relative_ned(o.lat, o.lon, o.alt, o.tgt_lat, o.tgt_lon, o.tgt_alt)


class RollGController:
    """Bank-angle and normal-load tracking on top of the F-16 FBW."""

    def __init__(self, k_phi=2.5, kp_g=0.08, ki_g=0.25):
        self.k_phi, self.kp_g, self.ki_g = k_phi, kp_g, ki_g
        self.i_g = 0.0

    def reset(self):
        self.i_g = 0.0

    def __call__(self, o: Obs, phi_cmd, g_cmd):
        ail = self.k_phi * wrap_pi(phi_cmd - o.phi) / P_FULL
        err = g_cmd - o.nz
        self.i_g = min(max(self.i_g + self.ki_g * err * DT, -0.6), 0.6)
        ff = (g_cmd - 1.0) / 5.0
        elev = -(ff + self.kp_g * err + self.i_g)
        return min(max(ail, -1.0), 1.0), min(max(elev, -1.0), 1.0)


def level_g(o: Obs, alt_cmd, k_h=0.003, k_vz=0.03):
    """G needed to hold altitude at the current bank."""
    climb = -o.v_ned[2]
    g = 1.0 + k_h * (alt_cmd - o.alt) - k_vz * climb
    return min(max(g / max(math.cos(o.phi), 0.3), -1.0), 6.0)


def speed_throttle(o: Obs, vc_cmd, k=0.03, base=0.6):
    return min(max(base + k * (vc_cmd - o.vc), 0.0), 1.0)


class Agent:
    name = "agent"

    def reset(self):
        pass

    def act(self, o: Obs) -> Command:
        raise NotImplementedError


class StraightLevel(Agent):
    name = "straight"

    def reset(self):
        self.alt = self.vc = None
        self.ctl = RollGController()

    def act(self, o):
        if self.alt is None:
            self.alt, self.vc = o.alt, 340 * KT
        ail, elev = self.ctl(o, 0.0, level_g(o, self.alt))
        return Command(ail, elev, 0.0, speed_throttle(o, self.vc))


class HostP2Like(Agent):
    """Imitates the host's built-in Player2: level flight, randomly Straight / Turn Left / Turn Right (60 deg)."""
    name = "hostp2"

    def __init__(self, seed=0, hold_s=(10.0, 30.0)):
        self.seed, self.hold_s = seed, hold_s

    def reset(self):
        self.rng = random.Random(self.seed)
        self.alt = None
        self.ctl = RollGController()
        self.phi_cmd, self.left = 0.0, 0

    def act(self, o):
        if self.alt is None:
            self.alt, self.vc = o.alt, 340 * KT
        if self.left <= 0:
            self.phi_cmd = math.radians(self.rng.choice([0.0, -60.0, 60.0]))
            self.left = int(self.rng.uniform(*self.hold_s) / DT)
        self.left -= 1
        ail, elev = self.ctl(o, self.phi_cmd, level_g(o, self.alt))
        return Command(ail, elev, 0.0, speed_throttle(o, self.vc))


class PurePursuit(Agent):
    """Lift vector on the target, pull proportional to angle-off. Full throttle. Crude floor protection."""
    name = "pursuit"

    def __init__(self, k_g=10.0, g_max=7.5, floor_m=1500.0):
        self.k_g, self.g_max, self.floor_m = k_g, g_max, floor_m

    def reset(self):
        self.ctl = RollGController()
        self.phi_cmd = 0.0

    def act(self, o):
        los_b = body_to_ned(o.phi, o.theta, o.psi).T @ rel_target_ned(o)
        off = math.atan2(math.hypot(los_b[1], los_b[2]), los_b[0])
        if off > math.radians(3.0):
            self.phi_cmd = o.phi + math.atan2(los_b[1], -los_b[2])
        g_cmd = min(1.0 + self.k_g * off, self.g_max)
        if o.alt < self.floor_m and o.v_ned[2] > 0:
            self.phi_cmd, g_cmd = 0.0, 6.0
        ail, elev = self.ctl(o, self.phi_cmd, g_cmd)
        return Command(ail, elev, 0.0, 1.0)


BOTS = {"straight": StraightLevel, "hostp2": HostP2Like, "pursuit": PurePursuit}
