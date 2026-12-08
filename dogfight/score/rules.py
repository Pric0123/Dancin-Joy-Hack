"""Official scoring and round arbitration (rules section 3, tables 3 and 4), frame for frame as the host scores.

Every rule interpretation is an explicit config knob; the defaults are the organizer's official answers:
- cone_half_deg: the 2 deg nose cone is a full angle, i.e. 1 deg half-angle (exactly 1.0 deg is inside).
- pos_sum: sum(P_t) is taken per frame ('frame', 60/s; 'second' integrates per second instead).
- aa_axis: the target's "tail" is its body axis.
"""
import math
from dataclasses import dataclass, field

from ..geometry import aspect_angle, track_angle
from ..io.units import FT

DT = 1.0 / 60.0

# Table 4: distance factor (metres; upper bound exclusive)
DISTANCE_FACTORS = ((150.0, 0.1), (500.0, 1.2), (1500.0, 1.0), (3000.0, 0.5), (math.inf, 0.1))


def distance_factor(r_m):
    for upper, f in DISTANCE_FACTORS:
        if r_m < upper:
            return f
    return DISTANCE_FACTORS[-1][1]


def angle_norm(a_rad):
    deg = math.degrees(abs(a_rad))
    return (90.0 - deg) / 90.0 if deg < 90.0 else 0.0


@dataclass
class ScoreConfig:
    cone_half_deg: float = 1.0
    min_range_m: float = 500 * FT
    max_range_m: float = 3000 * FT
    kill_time_s: float = 3.0
    round_time_s: float = 300.0
    crash_alt_m: float = 50.0
    collision_m: float = 15.0
    g_limit: float = 9.0
    # Organizer weight chart 2026-10-02 (the scoring formula of the tournament host):
    # S_kill = W_base * (1 + (300 - T_kill) / 300); S_adv = W_time*T_att - W_G*T_G + W_pos*sum(P_t), sum per frame.
    # The earlier reference values (1000 / 2000 / 1000 / 10, S_kill = W_base + 300 - T_kill): ScoreConfig.ref0918().
    w_base: float = 30000.0
    w_time: float = 10000.0
    w_g: float = 100.0
    w_pos: float = 1.0
    kill_form: str = "mult"     # 'mult' (official chart) | 'add' (earlier reference)
    pos_sum: str = "frame"      # 'frame' | 'second'
    aa_axis: str = "body"       # 'body' | 'velocity'

    @classmethod
    def ref0918(cls, **kw):
        return cls(w_base=1000.0, w_time=2000.0, w_g=1000.0, w_pos=10.0, kill_form="add", **kw)

    @property
    def kill_frames(self):
        return int(round(self.kill_time_s / DT))

    @property
    def max_frames(self):
        return int(round(self.round_time_s / DT))


@dataclass
class PlayerTally:
    attack_frames: int = 0
    over_g_frames: int = 0
    pos_sum_frame: float = 0.0   # sum of P_t over frames
    kill_frame: int = -1

    def t_att(self):
        return self.attack_frames * DT

    def t_g(self):
        return self.over_g_frames * DT

    def pos_sum(self, cfg):
        return self.pos_sum_frame if cfg.pos_sum == "frame" else self.pos_sum_frame * DT

    def s_adv(self, cfg):
        return cfg.w_time * self.t_att() - cfg.w_g * self.t_g() + cfg.w_pos * self.pos_sum(cfg)

    def s_kill(self, cfg):
        if self.kill_frame < 0:
            return 0.0
        bonus = cfg.round_time_s - self.kill_frame * DT
        if cfg.kill_form == "add":
            return cfg.w_base + bonus
        return cfg.w_base * (1.0 + bonus / cfg.round_time_s)

    def total(self, cfg):
        return self.s_adv(cfg) + self.s_kill(cfg)


@dataclass
class Truth:
    """Host-side truth for one aircraft, in a common local NED frame."""
    pos: "np.ndarray"
    v_ned: "np.ndarray"
    nose: "np.ndarray"
    alt: float
    nz: float


@dataclass
class FrameGeom:
    range_m: float
    ta: tuple       # (p1, p2) rad
    aa: tuple
    attacking: tuple
    p_t: tuple


@dataclass
class RoundResult:
    winner: int            # 1, 2, or 0 for draw
    reason: str            # kill / double_kill / crash / double_crash / collision / timeout
    frames: int
    tallies: tuple
    cfg: ScoreConfig = field(repr=False)

    def summary(self):
        lines = [f"winner=P{self.winner} reason={self.reason} t={self.frames * DT:.2f}s"]
        for i, t in enumerate(self.tallies, 1):
            lines.append(
                f"  P{i}: T_att={t.t_att():.2f}s T_G={t.t_g():.2f}s sumP(frame)={t.pos_sum_frame:.0f} "
                f"S_adv={t.s_adv(self.cfg):.0f} S_kill={t.s_kill(self.cfg):.0f} total={t.total(self.cfg):.0f}")
        return "\n".join(lines)


class Scorer:
    def __init__(self, cfg: ScoreConfig = None):
        self.cfg = cfg or ScoreConfig()
        self.tallies = (PlayerTally(), PlayerTally())
        self.frame = 0
        self.result = None

    def _attacking(self, ta, r):
        c = self.cfg
        return ta <= math.radians(c.cone_half_deg) and c.min_range_m <= r <= c.max_range_m

    def geometry(self, a: Truth, b: Truth):
        los_ab = b.pos - a.pos
        r = float((los_ab @ los_ab) ** 0.5)
        fwd_a = a.nose if self.cfg.aa_axis == "body" else a.v_ned
        fwd_b = b.nose if self.cfg.aa_axis == "body" else b.v_ned
        ta = (track_angle(a.nose, los_ab), track_angle(b.nose, -los_ab))
        aa = (aspect_angle(fwd_b, los_ab), aspect_angle(fwd_a, -los_ab))
        df = distance_factor(r)
        p_t = tuple(angle_norm(ta[i]) * df + angle_norm(aa[i]) * df for i in range(2))
        att = tuple(self._attacking(ta[i], r) for i in range(2))
        return FrameGeom(r, ta, aa, att, p_t)

    def update(self, a: Truth, b: Truth):
        """Call once per simulated frame after both aircraft stepped. Returns RoundResult when the round ends."""
        if self.result is not None:
            return self.result
        self.frame += 1
        c = self.cfg
        g = self.geometry(a, b)
        for i, (truth, tally) in enumerate(zip((a, b), self.tallies)):
            if g.attacking[i]:
                tally.attack_frames += 1
            if abs(truth.nz) > c.g_limit:              # organizer 09/22: |G| > 9 counts, both signs, every frame
                tally.over_g_frames += 1
            tally.pos_sum_frame += g.p_t[i]

        killed = [t.attack_frames >= c.kill_frames for t in self.tallies]
        crashed = [a.alt < c.crash_alt_m, b.alt < c.crash_alt_m]

        # organizer 2026-10-14: same-frame priority collision > crash > kill > timeout; a round that does not end as a
        # kill is decided on S_adv alone (so a kill reached in a collision / crash frame is no kill: no kill_frame)
        if g.range_m < c.collision_m:
            self._end_on_score("collision")
        elif any(crashed):
            # survivor wins; both down is not covered by the rules -> decide on S_adv
            if all(crashed):
                self._end_on_score("double_crash")
            else:
                self._finish(2 if crashed[0] else 1, "crash")
        elif any(killed):
            for t, k in zip(self.tallies, killed):
                if k and t.kill_frame < 0:
                    t.kill_frame = self.frame
            self._end(killed, "kill", "double_kill")
        elif self.frame >= c.max_frames:
            self._end_on_score("timeout")
        self.last_geom = g
        return self.result

    def _end(self, flags, single, double):
        if all(flags):
            self._end_on_score(double)
        else:
            self._finish(1 if flags[0] else 2, single)

    def _end_on_score(self, reason):
        s1, s2 = (t.s_adv(self.cfg) for t in self.tallies)
        self._finish(1 if s1 > s2 else 2 if s2 > s1 else 0, reason)

    def _finish(self, winner, reason):
        self.result = RoundResult(winner, reason, self.frame, self.tallies, self.cfg)
