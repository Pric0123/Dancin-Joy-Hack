"""Optional host-side command shaping, copied from the official env's process_joystick_action.

The tournament host applies commands exactly as sent (organizer answer); the filter stays available so the local
sim can also reproduce a filtered host.
"""
import math

from ..io.packets import Command

DEADBANDS = (0.01, 0.03, 0.06)
EXPONENTS = (1.0, 3.0, 3.0)
MAX_STEP = (0.050, 0.026, 0.013)
THROTTLE_STEP = 0.004


class OfficialFilter:
    def __init__(self, rudder_limit=1.0, throttle0=0.8):
        self.limits = (1.0, 1.0, rudder_limit)
        self.last = [0.0, 0.0, 0.0, throttle0]

    def __call__(self, cmd: Command) -> Command:
        raw = (cmd.aileron, cmd.elevator, cmd.rudder)
        out = []
        for i, a in enumerate(raw):
            if abs(a) < DEADBANDS[i]:
                a = 0.0
            a = math.copysign(abs(a) ** EXPONENTS[i], a)
            a = min(max(a, -self.limits[i]), self.limits[i])
            a = self.last[i] + min(max(a - self.last[i], -MAX_STEP[i]), MAX_STEP[i])
            out.append(a)
        t = min(max(cmd.throttle, 0.0), 1.0)
        out.append(self.last[3] + min(max(t - self.last[3], -THROTTLE_STEP), THROTTLE_STEP))
        self.last = out
        return Command(*out)

