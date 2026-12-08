"""Headless 1v1 round: two JSBSim F-16s, two agents, official scoring.

Agents receive exactly the decoded host packet (raw 26 doubles -> Obs), so the same agent code runs
here and against the real host.
"""
import math
import random
from dataclasses import dataclass, field

from ..io import geo
from ..io.packets import Command, obs_from_raw
from ..io.units import DEG, FT
from ..score.rules import DT, ScoreConfig, Scorer
from .acmi import AcmiWriter
from .actuator import OfficialFilter
from .aircraft import Aircraft

REF_LAT, REF_LON = 25.33, 121.23   # host sample round was here


@dataclass
class Setup:
    range_ft: float = 6000.0
    alt_ft: float = 15000.0
    heading_deg: float = 0.0     # P2 heading; P1 flies the reciprocal
    geometry: str = "abeam"      # 'abeam': P1 on P2's beam, opposite headings (host log + rules fig. 3); 'head_on';
                                 # 'custom': use rel_bearing_deg / rel_heading_deg
    side: int = -1               # -1: P1 on P2's left, +1: right
    vc_kts: float = 340.0
    rel_bearing_deg: float = 180.0   # custom: where P1 sits, measured from P2's nose (180 = dead six)
    rel_heading_deg: float = 0.0     # custom: P1 heading minus P2 heading
    dalt_ft: float = 0.0             # P1 altitude minus P2 altitude
    vc1_kts: float = None            # per-aircraft speed overrides
    vc2_kts: float = None

    @staticmethod
    def random(rng: random.Random, geometry="abeam"):
        return Setup(range_ft=rng.choice([3000.0, 6000.0, 9000.0]),
                     alt_ft=rng.uniform(10000.0, 20000.0),
                     heading_deg=rng.uniform(0.0, 360.0),
                     geometry=geometry, side=rng.choice([-1, 1]))

    def speeds(self):
        return (self.vc1_kts or self.vc_kts, self.vc2_kts or self.vc_kts)


def place(setup: Setup):
    """Returns ((lat, lon, alt_ft, psi) for P1, same for P2)."""
    h = setup.alt_ft * FT
    psi2 = setup.heading_deg
    r = setup.range_ft * FT
    if setup.geometry == "abeam":
        brg = psi2 + 90.0 * setup.side
        psi1 = psi2 + 180.0
    elif setup.geometry == "head_on":
        brg = psi2
        psi1 = psi2 + 180.0
    elif setup.geometry == "custom":
        brg = psi2 + setup.rel_bearing_deg
        psi1 = psi2 + setup.rel_heading_deg
    else:
        raise ValueError(setup.geometry)
    lat1, lon1 = geo.offset_latlon(REF_LAT * DEG, REF_LON * DEG, h,
                                   r * math.cos(brg * DEG), r * math.sin(brg * DEG))
    return ((lat1 / DEG, lon1 / DEG, setup.alt_ft + setup.dalt_ft, psi1 % 360.0),
            (REF_LAT, REF_LON, setup.alt_ft, psi2 % 360.0))


@dataclass
class MatchConfig:
    score: ScoreConfig = field(default_factory=ScoreConfig)
    cmd_delay_frames: int = 0     # extra frames between computing a command and the host applying it
    host_filter: bool = False     # apply the official process_joystick_action on the host side
    refuel: bool = False          # tanks are locked full every step instead (tournament host)
    gear_up: bool = True          # gear retracted at init on the tournament host
    jsbsim_root: str = None       # ablation physics (tools/patch_f16.py); None = official f16.xml
    acmi_path: str = None


def run_round(agent1, agent2, setup: Setup, cfg: MatchConfig = None, on_frame=None):
    cfg = cfg or MatchConfig()
    (p1, p2) = place(setup)
    v1, v2 = setup.speeds()
    ac = (Aircraft(*p1, vc_kts=v1, refuel=cfg.refuel, gear_up=cfg.gear_up, root=cfg.jsbsim_root),
          Aircraft(*p2, vc_kts=v2, refuel=cfg.refuel, gear_up=cfg.gear_up, root=cfg.jsbsim_root))
    filters = (OfficialFilter(), OfficialFilter()) if cfg.host_filter else None
    agents = (agent1, agent2)
    for a in agents:
        a.reset()
    ref = (REF_LAT * DEG, REF_LON * DEG, 0.0)
    scorer = Scorer(cfg.score)
    queues = ([Command()] * cfg.cmd_delay_frames, [Command()] * cfg.cmd_delay_frames)
    acmi = AcmiWriter(cfg.acmi_path) if cfg.acmi_path else None

    n = 0
    result = None
    while result is None:
        own = (ac[0].raw_own(), ac[1].raw_own())
        tgt = (ac[0].raw_tgt(), ac[1].raw_tgt())
        for i in range(2):
            if getattr(agents[i], "wants_truth", False):     # scripted bots may read sim truth
                agents[i].observe(ac[i], ac[1 - i], ref)
            obs = obs_from_raw(own[i] + tgt[1 - i])
            queues[i].append(agents[i].act(obs))
            cmd = queues[i].pop(0)
            ac[i].apply(filters[i](cmd) if filters else cmd)
        if acmi:
            acmi.frame(n, n * DT, [a.acmi_pose() for a in ac])
        for a in ac:
            a.step()
        n += 1
        result = scorer.update(ac[0].truth(ref), ac[1].truth(ref))
        if on_frame:
            on_frame(n, ac, scorer)
    if acmi:
        acmi.frame(0, n * DT, [a.acmi_pose() for a in ac])
        acmi.message(n * DT, f"P{result.winner} wins by {result.reason}")
        acmi.close()
    return result
