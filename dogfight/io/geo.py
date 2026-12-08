"""Geodesy: host lat/lon are *geocentric* degrees (position/lat-gc-deg), altitude is h-sl.

We convert to ECEF via the geodetic latitude of the sub-point, then to a local NED frame.
Over dogfight distances (< 20 km) this is accurate to well under a metre.
"""
import math

import numpy as np

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def geocentric_to_geodetic_lat(lat_gc_rad):
    # Exact on the ellipsoid surface; error from h != 0 is ~1e-9 rad at 6 km altitude.
    return math.atan(math.tan(lat_gc_rad) / (1.0 - WGS84_E2))


def ecef(lat_gc_rad, lon_rad, h_m):
    lat = geocentric_to_geodetic_lat(lat_gc_rad)
    sl, cl = math.sin(lat), math.cos(lat)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sl * sl)
    return np.array([
        (n + h_m) * cl * math.cos(lon_rad),
        (n + h_m) * cl * math.sin(lon_rad),
        (n * (1.0 - WGS84_E2) + h_m) * sl,
    ])


def ecef_to_ned_matrix(lat_gc_rad, lon_rad):
    lat = geocentric_to_geodetic_lat(lat_gc_rad)
    sl, cl = math.sin(lat), math.cos(lat)
    so, co = math.sin(lon_rad), math.cos(lon_rad)
    return np.array([
        [-sl * co, -sl * so, cl],
        [-so, co, 0.0],
        [-cl * co, -cl * so, -sl],
    ])


def relative_ned(ref_lat_gc, ref_lon, ref_h, lat_gc, lon, h):
    """NED position (m) of point (lat_gc, lon, h) relative to the reference point. Angles in rad."""
    d = ecef(lat_gc, lon, h) - ecef(ref_lat_gc, ref_lon, ref_h)
    return ecef_to_ned_matrix(ref_lat_gc, ref_lon) @ d


def offset_latlon(ref_lat_gc, ref_lon, ref_h, north_m, east_m):
    """Inverse of relative_ned for horizontal offsets at the same altitude (used to place aircraft)."""
    lat_gc, lon = ref_lat_gc, ref_lon
    for _ in range(4):  # Newton-style refinement on the linearised inverse
        ned = relative_ned(ref_lat_gc, ref_lon, ref_h, lat_gc, lon, ref_h)
        lat = geocentric_to_geodetic_lat(lat_gc)
        r_n = WGS84_A * (1 - WGS84_E2) / (1 - WGS84_E2 * math.sin(lat) ** 2) ** 1.5 + ref_h
        r_e = (WGS84_A / math.sqrt(1 - WGS84_E2 * math.sin(lat) ** 2) + ref_h) * math.cos(lat)
        lat_gc += (north_m - ned[0]) / r_n
        lon += (east_m - ned[1]) / r_e
    return lat_gc, lon
