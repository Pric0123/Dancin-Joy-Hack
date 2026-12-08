import math
import random

import numpy as np
import pytest

from dogfight.io import geo
from dogfight.io.packets import obs_from_raw
from dogfight.io.units import DEG, FT, KT
from dogfight.score.rules import ScoreConfig
from dogfight.sim.aircraft import Aircraft
from dogfight.sim.bots import HostP2Like, PurePursuit, StraightLevel
from dogfight.sim.match import MatchConfig, Setup, place, run_round


def test_initial_speed_is_340_kcas():
    ac = Aircraft(25.33, 121.23, 15657.0, 352.0)
    o = obs_from_raw(ac.raw_own() + ac.raw_tgt())
    assert o.vc / KT == pytest.approx(340.0, abs=0.5)
    # host log at 15657 ft: Vt 713.7 fps
    assert o.vt / FT == pytest.approx(713.7, abs=3.0)


def test_nz_reported_positive_like_host():
    ac = Aircraft(25.33, 121.23, 15000.0, 0.0)
    for _ in range(60):
        ac.step()
    assert obs_from_raw(ac.raw_own() + ac.raw_tgt()).nz > 0


@pytest.mark.parametrize("geometry,side", [("abeam", -1), ("abeam", 1), ("head_on", -1)])
def test_placement(geometry, side):
    s = Setup(range_ft=6000.0, alt_ft=15000.0, heading_deg=30.0, geometry=geometry, side=side)
    p1, p2 = place(s)
    h = 15000.0 * FT
    ned = geo.relative_ned(p2[0] * DEG, p2[1] * DEG, h, p1[0] * DEG, p1[1] * DEG, h)
    assert math.hypot(ned[0], ned[1]) == pytest.approx(6000.0 * FT, abs=1.0)
    assert (p1[3] - p2[3]) % 360 == pytest.approx(180.0)
    brg = math.degrees(math.atan2(ned[1], ned[0])) % 360
    expected = (30.0 + (90.0 * side if geometry == "abeam" else 0.0)) % 360
    assert brg == pytest.approx(expected, abs=0.1)


def test_round_is_deterministic():
    s = Setup(range_ft=3000.0, alt_ft=12000.0, heading_deg=10.0)
    cfg = MatchConfig(score=ScoreConfig(round_time_s=20.0))
    r1 = run_round(PurePursuit(), HostP2Like(seed=3), s, cfg)
    r2 = run_round(PurePursuit(), HostP2Like(seed=3), s, cfg)
    assert (r1.winner, r1.reason, r1.frames) == (r2.winner, r2.reason, r2.frames)
    assert r1.tallies[0].pos_sum_frame == r2.tallies[0].pos_sum_frame


def test_straight_level_holds_altitude_and_speed():
    s = Setup(range_ft=9000.0, alt_ft=15000.0)
    seen = {}

    def grab(n, ac, scorer):
        if n == 60 * 30:
            seen["alt"] = ac[1].fdm["position/h-sl-ft"]
            seen["kcas"] = ac[1].fdm["velocities/vc-kts"]

    run_round(StraightLevel(), StraightLevel(), s, MatchConfig(score=ScoreConfig(round_time_s=31.0)), on_frame=grab)
    assert seen["alt"] == pytest.approx(15000.0, abs=300.0)
    assert seen["kcas"] == pytest.approx(340.0, abs=25.0)   # gear retracted at init: a few knots faster
