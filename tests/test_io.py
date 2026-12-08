import math

import numpy as np
import pytest

from dogfight.geometry import unwrap_rate, wrap_pi
from dogfight.io import geo
from dogfight.io.packets import (CMD_SIZE, OBS_SIZE, Command, decode_cmd, decode_obs, encode_cmd,
                                 encode_obs)
from dogfight.io.units import DEG, FT


def test_packet_sizes():
    assert OBS_SIZE == 208
    assert CMD_SIZE == 30


def test_cmd_layout_matches_official_player():
    data = encode_cmd(Command(0.5, -0.25, 0.125, 0.75), 2)
    import struct
    assert struct.unpack("<fffff10s", data) == (0.5, -0.25, 0.125, 0.75, 2.0, b"PLAYER_CMD")


def test_cmd_roundtrip_and_clipping():
    cmd, state = decode_cmd(encode_cmd(Command(2.0, -3.0, 0.1, 1.5), 1))
    assert (cmd.aileron, cmd.elevator, cmd.throttle, state) == (1.0, -1.0, 1.0, 1)
    assert cmd.rudder == pytest.approx(0.1)


def test_decode_cmd_rejects_bad_tail():
    bad = encode_cmd(Command(), 2)[:-1] + b"X"
    assert decode_cmd(bad) is None


def test_obs_decode_units_and_order():
    raw = list(range(26))
    raw[0], raw[1], raw[2] = 25.0, 121.0, 10000.0
    raw[12], raw[14] = 573.7, 1.02
    o = decode_obs(encode_obs(raw))
    assert o.lat == pytest.approx(25.0 * DEG)
    assert o.alt == pytest.approx(10000.0 * FT)
    assert o.vc == pytest.approx(573.7 * FT)      # index 12 is calibrated airspeed, not closure
    assert o.nz == pytest.approx(1.02)
    assert o.tgt_v_ned == pytest.approx(np.array([23, 24, 25]) * FT)


def test_obs_decode_keeps_float64_precision():
    raw = [0.0] * 26
    raw[1] = 121.2169113
    o = decode_obs(encode_obs(raw))
    assert o.lon / DEG == pytest.approx(121.2169113, abs=1e-9)


def test_obs_wrong_size_ignored():
    assert decode_obs(b"\x00" * 207) is None


def test_wrap_and_unwrap_rate():
    assert wrap_pi(math.radians(359) - math.radians(1)) == pytest.approx(math.radians(-2))
    rate = unwrap_rate(math.radians(1), math.radians(359), 1.0 / 60)
    assert rate > 0 and rate == pytest.approx(math.radians(2) * 60)


def test_relative_ned_roundtrip():
    lat0, lon0, h = 25.33 * DEG, 121.23 * DEG, 4500.0
    lat, lon = geo.offset_latlon(lat0, lon0, h, 1500.0, -2000.0)
    ned = geo.relative_ned(lat0, lon0, h, lat, lon, h)
    assert ned[0] == pytest.approx(1500.0, abs=0.05)
    assert ned[1] == pytest.approx(-2000.0, abs=0.05)
    assert abs(ned[2]) < 0.5   # earth curvature drop over 2.5 km is ~0.5 m


def test_relative_ned_altitude_is_down_negative():
    lat0, lon0 = 25.33 * DEG, 121.23 * DEG
    ned = geo.relative_ned(lat0, lon0, 3000.0, lat0, lon0, 3100.0)
    assert ned[2] == pytest.approx(-100.0, abs=1e-6)


def test_host_log_sample_range():
    # player2_runtime.log initial positions: P2 25.330959N 121.237602E, P1 25.328251N 121.216911E
    ned = geo.relative_ned(25.330959 * DEG, 121.237602 * DEG, 0.0, 25.328251 * DEG, 121.216911 * DEG, 0.0)
    assert 2050 < np.hypot(ned[0], ned[1]) < 2150
