"""Unit constants. The only module allowed to know about ft / kt / deg conversions."""
import math

FT = 0.3048                 # m per ft
KT = 1852.0 / 3600.0        # m/s per knot
DEG = math.pi / 180.0       # rad per deg
G0 = 9.80665                # m/s^2


def ft_to_m(x):
    return x * FT


def m_to_ft(x):
    return x / FT


def kt_to_mps(x):
    return x * KT


def mps_to_kt(x):
    return x / KT
