"""Shared geometry: angle wrapping, attitude matrices, engagement angles. All SI / radians."""
import math

import numpy as np


def wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def unwrap_rate(curr, prev, dt):
    return wrap_pi(curr - prev) / dt


def body_to_ned(phi, theta, psi):
    """DCM for 3-2-1 Euler angles: v_ned = C @ v_body."""
    cf, sf = math.cos(phi), math.sin(phi)
    ct, st = math.cos(theta), math.sin(theta)
    cp, sp = math.cos(psi), math.sin(psi)
    return np.array([
        [ct * cp, sf * st * cp - cf * sp, cf * st * cp + sf * sp],
        [ct * sp, sf * st * sp + cf * cp, cf * st * sp - sf * cp],
        [-st, sf * ct, cf * ct],
    ])


def nose_vector(phi, theta, psi):
    """Body x-axis expressed in NED (independent of roll)."""
    ct = math.cos(theta)
    return np.array([ct * math.cos(psi), ct * math.sin(psi), -math.sin(theta)])


def angle_between(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    c = float(np.dot(a, b) / (na * nb))
    return math.acos(min(1.0, max(-1.0, c)))


def track_angle(own_fwd, los):
    """TA: angle between own nose (or velocity) and the line of sight own->target. 0 = pointing at him."""
    return angle_between(own_fwd, los)


def aspect_angle(tgt_fwd, los):
    """AA: angle off the target's tail as seen from the target. 0 = we are dead six.

    Measured between the target's tail (-tgt_fwd) and the vector target->own (-los),
    which equals angle(tgt_fwd, los).
    """
    return angle_between(tgt_fwd, los)
