"""Scripted opponents on the GPU: batched torch ports of dogfight/sim/bots.py PurePursuit and
HostP2Like (StraightLevel = HostP2Like(choices_deg=(0,))) with its RollGController, level_g and speed_throttle. The CPU
math is reproduced term by term (P_FULL, wrap_pi, body_to_ned^T @ relative NED, the 3 deg / 1500 m / 6 G / 7.5 G
constants, the +-0.6 integrator clamp, the 340 KCAS speed hold); only the timing differs:

  Timing: the CPU bots act on every 60 Hz host packet with DT = 1/60 s. The GPU world applies side-1 commands once per
  10 Hz decision and holds them 6 frames (TrainDuel adds its 0-2 frame latency / packet loss on top, as for every
  player), so here the controller runs ONCE PER DECISION with dt = 0.1 s: the G integrator steps by ki_g * err * 0.1
  and HostP2Like's hold time counts decisions, int(U(10, 30) s / 0.1 s).

  Inputs (bot_truth): the truth of the bot aircraft and of its target from the env's aircraft batch = the quantities
  the CPU bot reads from its packet: roll / pitch / heading (Euler from the quaternion, as GpuDuel._packet), body -> NED
  DCM, altitude = -down (m), NED velocity (m/s), nz (G, positive into the seat), calibrated airspeed (m/s) and the
  target's position relative to its own (NED m; the GPU world is flat where the CPU uses geo.relative_ned).

  Output: (k, 4) commands in env.step's convention - aileron, elevator, rudder in [-1, 1], throttle in [0, 1] - i.e. the
  space of gpusim.train.to_cmd(act) rows of a network opponent; continuous (not binned), as the CPU bot sends them.

  State per aircraft (G integrator, held bank command, hold timer, start altitude) is reset by reset_where(mask) with
  the env's pair resets; a bot object is sized for one contiguous block and acts on all of its rows every decision.

    bot = PurePursuit(k, "cuda")            # or HostP2Like(k, "cuda", seed=1)
    cmd[rows] = bot.act(bot_truth(env, own_rows, target_rows))
    bot.reset_where(done_of_those_pairs)
"""
import math

import torch

FT = 0.3048
KT = 1852.0 / 3600.0                    # m/s per knot (dogfight.io.units.KT)
P_FULL = 1.0 / 0.31821                  # rad/s roll rate at full aileron (f16.xml roll-rate-norm gain)
DT_DEC = 0.1                            # one GPU decision = 6 frames of 1/60 s


def wrap_pi(a):
    """dogfight.geometry.wrap_pi: (a + pi) mod 2 pi - pi (floor modulo, as Python's % on floats)."""
    return torch.remainder(a + math.pi, 2.0 * math.pi) - math.pi


def bot_truth(env, own, tgt):
    """Packet quantities of aircraft rows `own` (index tensor or slice into the env's 2N aircraft) and of their targets
    `tgt` (same length): SI units, as dogfight.io.packets.Obs carries them."""
    ac = env.ac
    phi, th, psi = ac.euler()
    C = ac.dcm_bn()
    pos = ac.pos * FT
    v = ac.v_ned() * FT
    return dict(phi=phi[own], theta=th[own], psi=psi[own], C=C[own], alt=-pos[own, 2], v_ned=v[own], nz=ac.nz()[own],
                vc=ac.P["velocities/vc-fps"][own] * FT, rel=pos[tgt] - pos[own])


class RollG:
    """bots.RollGController: bank-angle and normal-load tracking on top of the F-16 FBW, per aircraft."""

    def __init__(self, n, device, k_phi=2.5, kp_g=0.08, ki_g=0.25, dt=DT_DEC):
        self.k_phi, self.kp_g, self.ki_g, self.dt = k_phi, kp_g, ki_g, dt
        self.i_g = torch.zeros(n, device=device)

    def reset_where(self, m):
        self.i_g = torch.where(m, torch.zeros_like(self.i_g), self.i_g)

    def __call__(self, s, phi_cmd, g_cmd):
        ail = self.k_phi * wrap_pi(phi_cmd - s["phi"]) / P_FULL
        err = g_cmd - s["nz"]
        self.i_g = (self.i_g + self.ki_g * err * self.dt).clamp(-0.6, 0.6)
        ff = (g_cmd - 1.0) / 5.0
        elev = -(ff + self.kp_g * err + self.i_g)
        return ail.clamp(-1.0, 1.0), elev.clamp(-1.0, 1.0)


def level_g(s, alt_cmd, k_h=0.003, k_vz=0.03):
    """bots.level_g: G needed to hold altitude at the current bank."""
    climb = -s["v_ned"][:, 2]
    g = 1.0 + k_h * (alt_cmd - s["alt"]) - k_vz * climb
    return (g / torch.cos(s["phi"]).clamp_min(0.3)).clamp(-1.0, 6.0)


def speed_throttle(s, vc_cmd, k=0.03, base=0.6):
    """bots.speed_throttle (vc in m/s)."""
    return (base + k * (vc_cmd - s["vc"])).clamp(0.0, 1.0)


class PurePursuit:
    """bots.PurePursuit: lift vector on the target, pull 1 + k_g x angle-off (max g_max), full throttle; below floor_m
    and descending: wings level, 6 G. The bank command is held while the angle-off is <= 3 deg (as the CPU bot)."""
    name = "pursuit"

    def __init__(self, n, device, k_g=10.0, g_max=7.5, floor_m=1500.0, dt=DT_DEC, seed=0):
        self.n, self.dev = n, torch.device(device)
        self.k_g, self.g_max, self.floor_m = k_g, g_max, floor_m
        self.ctl = RollG(n, self.dev, dt=dt)
        self.phi_cmd = torch.zeros(n, device=self.dev)
        self.off = torch.zeros(n, device=self.dev)             # diagnostics: angle-off of the last act (rad)

    def reset_where(self, m):
        self.ctl.reset_where(m)
        self.phi_cmd = torch.where(m, torch.zeros_like(self.phi_cmd), self.phi_cmd)

    def act(self, s):
        los_b = torch.einsum("nji,nj->ni", s["C"], s["rel"])     # body_to_ned(phi, theta, psi).T @ rel
        off = torch.atan2(torch.hypot(los_b[:, 1], los_b[:, 2]), los_b[:, 0])
        self.phi_cmd = torch.where(off > math.radians(3.0), s["phi"] + torch.atan2(los_b[:, 1], -los_b[:, 2]),
                                   self.phi_cmd)
        g_cmd = (1.0 + self.k_g * off).clamp(max=self.g_max)
        low = (s["alt"] < self.floor_m) & (s["v_ned"][:, 2] > 0)
        self.phi_cmd = torch.where(low, torch.zeros_like(self.phi_cmd), self.phi_cmd)
        g_cmd = torch.where(low, torch.full_like(g_cmd, 6.0), g_cmd)
        self.off = off
        ail, elev = self.ctl(s, self.phi_cmd, g_cmd)
        z = torch.zeros_like(ail)
        return torch.stack([ail, elev, z, z + 1.0], 1)


class HostP2Like:
    """bots.HostP2Like (the host's built-in Player2): level flight at its start altitude (the altitude at its first act
    after a reset), bank 0 / -60 / +60 deg drawn uniformly and held U(10, 30) s, 340 KCAS by speed_throttle.
    choices_deg=(0,) is bots.StraightLevel. Random draws from its own torch generator (the CPU bot re-seeds
    random.Random(seed) every round; here every aircraft draws its own sequence)."""
    name = "hostp2"

    def __init__(self, n, device, seed=0, hold_s=(10.0, 30.0), choices_deg=(0.0, -60.0, 60.0), dt=DT_DEC):
        self.n, self.dev, self.dt = n, torch.device(device), dt
        self.hold_s = hold_s
        self.choices = torch.tensor([math.radians(c) for c in choices_deg], device=self.dev)
        self.g = torch.Generator(device=self.dev).manual_seed(int(seed))
        self.ctl = RollG(n, self.dev, dt=dt)
        self.vc_cmd = 340.0 * KT
        self.alt = torch.zeros(n, device=self.dev)
        self.fresh = torch.ones(n, dtype=torch.bool, device=self.dev)
        self.phi_cmd = torch.zeros(n, device=self.dev)
        self.left = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.n_switch = torch.zeros((), dtype=torch.long, device=self.dev)   # diagnostics: bank draws

    def reset_where(self, m):
        self.ctl.reset_where(m)
        self.fresh = self.fresh | m
        self.phi_cmd = torch.where(m, torch.zeros_like(self.phi_cmd), self.phi_cmd)
        self.left = torch.where(m, torch.zeros_like(self.left), self.left)

    def act(self, s):
        self.alt = torch.where(self.fresh, s["alt"], self.alt)
        self.fresh = torch.zeros_like(self.fresh)
        new = self.left <= 0
        pick = torch.randint(0, len(self.choices), (self.n,), device=self.dev, generator=self.g)
        lo, hi = self.hold_s
        hold = ((lo + (hi - lo) * torch.rand(self.n, device=self.dev, generator=self.g)) / self.dt).long()
        self.phi_cmd = torch.where(new, self.choices[pick], self.phi_cmd)
        self.left = torch.where(new, hold, self.left) - 1
        self.n_switch += new.sum()
        ail, elev = self.ctl(s, self.phi_cmd, level_g(s, self.alt))
        z = torch.zeros_like(ail)
        return torch.stack([ail, elev, z, speed_throttle(s, self.vc_cmd)], 1)


BOTS = {"pursuit": PurePursuit, "hostp2": HostP2Like}
