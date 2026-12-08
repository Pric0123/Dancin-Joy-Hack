"""One JSBSim F-16, initialised the way the host appears to do it (no trim, engine running, infinite fuel)."""

import jsbsim
import numpy as np

from ..geometry import nose_vector
from ..io import geo
from ..io.packets import Command
from ..io.units import DEG, FT
from ..score.rules import Truth

OWN_PROPS = (
    "position/lat-gc-deg", "position/long-gc-deg", "position/h-sl-ft",
    "attitude/phi-deg", "attitude/theta-deg", "attitude/psi-deg",
    "velocities/v-north-fps", "velocities/v-east-fps", "velocities/v-down-fps",
    "velocities/p-rad_sec", "velocities/q-rad_sec", "velocities/r-rad_sec",
    "velocities/vc-fps", "velocities/vt-fps", "accelerations/n-pilot-z-norm",
    "velocities/u-fps", "velocities/v-fps", "velocities/w-fps",
    "aero/alpha-deg", "aero/beta-deg",
)
TGT_PROPS = OWN_PROPS[:3] + OWN_PROPS[6:9]

# Raw JSBSim n-pilot-z-norm is negative for positive G. The host log reads +1.02 in level flight
# and +0.46 while frozen at an untrimmed IC (raw JSBSim gives -0.46 there), so the host flips it.
HOST_NZ_SIGN = -1.0


# Tournament host: at the match the host locks all four tanks full before every fdm.run().
FULL_TANKS_LBS = (3486.0, 3486.0, 2991.0, 2991.0)


class Aircraft:
    def __init__(self, lat_deg, lon_deg, alt_ft, psi_deg, vc_kts=340.0, throttle=0.8, dt=1.0 / 60.0,
                 theta_deg=0.0, phi_deg=0.0, refuel=False, gear_up=True, root=None, fuel_lock=True):
        """refuel/gear_up: host behaviour is unverified. Defaults mirror the official env: refuel=1 (which fills
        all four tanks, +48% weight by ~105 s) and the gear left down (pip jsbsim 1.3.1 starts gear-pos 1.0).
        root: JSBSim data root; None = the installed (official) one. tools/patch_f16.py builds ablation roots."""
        f = jsbsim.FGFDMExec(root)
        f.set_debug_level(0)
        f.load_model("f16")
        f.set_dt(dt)
        f["ic/lat-gc-deg"] = lat_deg
        f["ic/long-gc-deg"] = lon_deg
        f["ic/h-sl-ft"] = alt_ft
        f["ic/psi-true-deg"] = psi_deg
        f["ic/theta-deg"] = theta_deg
        f["ic/phi-deg"] = phi_deg
        # Must be set last: setting lat/lon afterwards silently resets the airspeed
        # (the official env has this bug and starts at ~227 KCAS instead of 340).
        f["ic/vc-kts"] = vc_kts
        f.run_ic()
        f["propulsion/starter_cmd"] = 1
        f["propulsion/refuel"] = 1 if refuel else 0
        self.fuel_lock = fuel_lock
        if fuel_lock:
            for i, lbs in enumerate(FULL_TANKS_LBS):
                f[f"propulsion/tank[{i}]/contents-lbs"] = lbs
        if gear_up:                       # tournament host: air start, gear fully retracted at init
            f["gear/gear-cmd-norm"] = 0.0
            f["gear/gear-pos-norm"] = 0.0
            for i in range(3):
                f[f"gear/unit[{i}]/pos-norm"] = 0.0
        f.run()
        f["propulsion/active_engine"] = True
        f["propulsion/set-running"] = -1
        f["fcs/throttle-cmd-norm"] = throttle
        self.fdm = f

    @classmethod
    def from_state(cls, lat_deg, lon_deg, alt_ft, phi_deg, theta_deg, psi_deg, uvw_fps, pqr_rad_s, throttle=0.8,
                   dt=1.0 / 60.0, gear_up=True, root=None, fuel_lock=True):
        """An aircraft re-created from a full kinematic state (what a host packet carries: attitude, body velocities,
        rates), for look-ahead forks where the exact JSBSim history is not available (match time). Engine and FCS
        internal states start fresh (the engine running at the given throttle, filters at rest)."""
        self = cls.__new__(cls)
        f = jsbsim.FGFDMExec(root)
        f.set_debug_level(0)
        f.load_model("f16")
        f.set_dt(dt)
        f["ic/lat-gc-deg"] = lat_deg
        f["ic/long-gc-deg"] = lon_deg
        f["ic/h-sl-ft"] = alt_ft
        f["ic/psi-true-deg"] = psi_deg
        f["ic/theta-deg"] = theta_deg
        f["ic/phi-deg"] = phi_deg
        f["ic/p-rad_sec"], f["ic/q-rad_sec"], f["ic/r-rad_sec"] = (float(x) for x in pqr_rad_s)
        # body velocities last: later lat/lon writes reset the airspeed (as ic/vc-kts in __init__)
        f["ic/u-fps"], f["ic/v-fps"], f["ic/w-fps"] = (float(x) for x in uvw_fps)
        f.run_ic()
        f["propulsion/starter_cmd"] = 1
        f["propulsion/refuel"] = 0
        self.fuel_lock = fuel_lock
        if fuel_lock:
            for i, lbs in enumerate(FULL_TANKS_LBS):
                f[f"propulsion/tank[{i}]/contents-lbs"] = lbs
        if gear_up:
            f["gear/gear-cmd-norm"] = 0.0
            f["gear/gear-pos-norm"] = 0.0
            for i in range(3):
                f[f"gear/unit[{i}]/pos-norm"] = 0.0
        f.run()
        f["propulsion/active_engine"] = True
        f["propulsion/set-running"] = -1
        f["fcs/throttle-cmd-norm"] = throttle
        self.fdm = f
        return self

    def apply(self, cmd: Command):
        c = cmd.clipped()
        f = self.fdm
        f["fcs/aileron-cmd-norm"] = c.aileron
        f["fcs/elevator-cmd-norm"] = c.elevator
        f["fcs/rudder-cmd-norm"] = c.rudder
        f["fcs/throttle-cmd-norm"] = c.throttle

    def step(self):
        if self.fuel_lock:                                   # host: tanks locked full every step
            f = self.fdm
            for i, lbs in enumerate(FULL_TANKS_LBS):
                f[f"propulsion/tank[{i}]/contents-lbs"] = lbs
        self.fdm.run()

    def raw_own(self):
        f = self.fdm
        r = [f[p] for p in OWN_PROPS]
        r[14] *= HOST_NZ_SIGN
        return r

    def raw_tgt(self):
        f = self.fdm
        return [f[p] for p in TGT_PROPS]

    def truth(self, ref):
        """ref = (lat_gc_rad, lon_rad, h_m) origin of the shared NED frame."""
        f = self.fdm
        pos = geo.relative_ned(*ref, f["position/lat-gc-deg"] * DEG, f["position/long-gc-deg"] * DEG,
                               f["position/h-sl-ft"] * FT)
        v = [f["velocities/v-north-fps"] * FT, f["velocities/v-east-fps"] * FT, f["velocities/v-down-fps"] * FT]
        return Truth(
            pos=pos,
            v_ned=np.array(v),
            nose=nose_vector(f["attitude/phi-rad"], f["attitude/theta-rad"], f["attitude/psi-rad"]),
            alt=f["position/h-sl-ft"] * FT,
            nz=f["accelerations/n-pilot-z-norm"] * HOST_NZ_SIGN,
        )

    def acmi_pose(self):
        f = self.fdm
        return (f["position/long-gc-deg"], f["position/lat-geod-deg"], f["position/h-sl-ft"] * FT,
                f["attitude/phi-deg"], f["attitude/theta-deg"], f["attitude/psi-deg"])
