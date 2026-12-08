import math

import numpy as np
import pytest

from dogfight.io.units import FT
from dogfight.score.rules import DT, ScoreConfig, Scorer, Truth, angle_norm, distance_factor

NORTH = np.array([1.0, 0.0, 0.0])
SOUTH = -NORTH


def truth(n, e=0.0, d=-5000.0, fwd=NORTH, nz=1.0):
    return Truth(pos=np.array([n, e, d]), v_ned=200.0 * fwd, nose=fwd, alt=-d, nz=nz)


def test_distance_factor_table():
    assert distance_factor(100) == 0.1
    assert distance_factor(150) == 1.2
    assert distance_factor(499.9) == 1.2
    assert distance_factor(500) == 1.0
    assert distance_factor(2999) == 0.5
    assert distance_factor(3000) == 0.1


def test_angle_norm():
    assert angle_norm(0.0) == 1.0
    assert angle_norm(math.radians(45)) == pytest.approx(0.5)
    assert angle_norm(math.radians(90)) == 0.0
    assert angle_norm(math.radians(170)) == 0.0


def test_dead_six_geometry():
    s = Scorer()
    g = s.geometry(truth(0.0), truth(300.0))   # P1 300 m behind P2, both heading north
    assert g.ta[0] == pytest.approx(0.0) and g.aa[0] == pytest.approx(0.0)
    assert g.ta[1] == pytest.approx(math.pi) and g.aa[1] == pytest.approx(math.pi)
    assert g.attacking == (True, False)
    assert g.p_t[0] == pytest.approx(2.4)      # (1 + 1) * 1.2
    assert g.p_t[1] == 0.0


def test_head_on_both_attack_and_get_ta_points():
    s = Scorer()
    g = s.geometry(truth(0.0), truth(600.0, fwd=SOUTH))
    assert g.attacking == (True, True)        # no aspect requirement in the rules
    assert g.p_t == pytest.approx((1.0, 1.0))  # TA_norm 1, AA_norm 0, DF 1.0


@pytest.mark.parametrize("r_ft,expected", [(499, False), (501, True), (2999, True), (3001, False)])
def test_attack_range_gate(r_ft, expected):
    g = Scorer().geometry(truth(0.0), truth(r_ft * FT))
    assert g.attacking[0] is expected


def test_cone_half_angle():
    r = 300.0
    inside = truth(r * math.cos(math.radians(0.9)), r * math.sin(math.radians(0.9)))
    outside = truth(r * math.cos(math.radians(1.1)), r * math.sin(math.radians(1.1)))
    assert Scorer().geometry(truth(0.0), inside).attacking[0]
    assert not Scorer().geometry(truth(0.0), outside).attacking[0]
    assert Scorer(ScoreConfig(cone_half_deg=2.0)).geometry(truth(0.0), outside).attacking[0]


def test_kill_is_cumulative_not_continuous():
    s = Scorer()
    on, off = (truth(0.0), truth(300.0)), (truth(0.0), truth(300.0, e=50.0))
    for _ in range(100):
        assert s.update(*on) is None
    for _ in range(50):
        assert s.update(*off) is None
    res = None
    for _ in range(80):
        res = s.update(*on)
    assert res is not None and res.winner == 1 and res.reason == "kill"
    assert s.tallies[0].attack_frames == 180
    assert res.frames == 230
    assert s.tallies[0].s_kill(s.cfg) == pytest.approx(30000 * (1 + (300 - 230 * DT) / 300))
    assert s.tallies[0].s_kill(ScoreConfig.ref0918()) == pytest.approx(1000 + 300 - 230 * DT)


def test_crash_survivor_wins():
    res = Scorer().update(truth(0.0, d=-49.0), truth(2000.0))
    assert res.winner == 2 and res.reason == "crash"


def test_collision_decided_on_advantage():
    s = Scorer()
    for _ in range(10):
        s.update(truth(0.0), truth(300.0))        # P1 builds position advantage
    res = s.update(truth(0.0), truth(10.0))
    assert res.reason == "collision" and res.winner == 1


def test_timeout_and_over_g():
    s = Scorer(ScoreConfig(round_time_s=1.0))
    res = None
    for _ in range(60):
        res = s.update(truth(0.0, nz=9.5), truth(5000.0, e=5000.0, fwd=SOUTH))
    assert res.reason == "timeout"
    assert s.tallies[0].t_g() == pytest.approx(1.0)
    assert s.tallies[0].s_adv(s.cfg) == pytest.approx(s.tallies[0].pos_sum(s.cfg) - 100.0 * 1.0)


def test_pos_sum_modes_differ_by_frame_rate():
    s = Scorer()
    for _ in range(60):
        s.update(truth(0.0), truth(300.0, e=100.0))
    t = s.tallies[0]
    assert t.pos_sum(ScoreConfig(pos_sum="frame")) == pytest.approx(60 * t.pos_sum(ScoreConfig(pos_sum="second")))


def test_same_frame_crash_beats_kill():
    # organizer 2026-10-14: same-frame priority collision > crash > kill > timeout. P1 holds P2 in the cone (TA 0.95 deg
    # at 300 m) for 179 frames, then completes 3 s on the frame it sinks below 50 m: the round is P1's crash, not a kill.
    s = Scorer()
    for _ in range(179):
        assert s.update(truth(0.0, d=-60.0), truth(300.0, d=-65.0)) is None
    res = s.update(truth(0.0, d=-49.0), truth(300.0, d=-54.0))
    assert s.tallies[0].attack_frames == 180
    assert res.reason == "crash" and res.winner == 2
    assert s.tallies[0].kill_frame < 0 and s.tallies[0].s_kill(s.cfg) == 0


def test_same_frame_collision_beats_crash():
    s = Scorer()
    for _ in range(10):
        s.update(truth(0.0, d=-60.0), truth(300.0, d=-65.0))   # P1 builds position advantage
    res = s.update(truth(0.0, d=-49.0), truth(10.0, d=-55.0))  # P1 below 50 m and 11.7 m from P2: collision first
    assert res.reason == "collision" and res.winner == 1
