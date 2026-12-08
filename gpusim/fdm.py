"""Batched F-16 flight dynamics on the GPU: tens of thousands of JSBSim-equivalent F-16s stepped as one tensor batch.

The aerodynamics and the flight-control system are NOT re-derived: an interpreter reads the official f16.xml
(function / table / FCS-component definitions) and evaluates them as torch tensors over a batch of aircraft, so the
flaperon artefact, alpha limiter and FBW behaviour come out as in JSBSim. Simplifications (rough by design, labelled):
  - flat-earth 6-DOF (NED, no Coriolis / curvature terms), integrated as below at dt = 1/60. earth='jsbsim' (default
    since the 2026-10-07 review): the standard atmosphere on GEOPOTENTIAL altitude h R / (R + h), R = 6356766 m, as
    JSBSim's FGStandardAtmosphere (T / P / rho / a equal to JSBSim's within 0.001 % at 0.5-40 kft; the geometric
    altitude used before gave rho -0.016 / -0.036 / -0.066 / -0.16 % at 10 / 15 / 20 / 30 kft, qbar 0.21 psf low at
    430 KCAS 15 kft) and gravity = WGS84 normal gravity at the match latitude (MATCH_LAT_DEG; gravitation + the
    rotating earth's centrifugal part, which JSBSim gets by integrating in ECI) minus the free-air gradient: 32.088 /
    32.072 / 32.057 ft/s^2 at 10 / 15 / 20 kft instead of 32.174 (0.3 % too heavy). Validation gate (random
    sticks, state injected, 7 seeds x 36 runs pooled): attitude error median 0.058, p90 0.65 deg, every seed p90 <= 1.12 (the
    geometric atmosphere / 32.174: seeds 2 and 5 failed, p90 2.13 / 5.30). earth='legacy': geometric-altitude
    atmosphere and constant 32.174 ft/s^2, bit for bit.
    n-pilot is still normalised by JSBSim's SLgravity 32.174 (measured: -fbz/m / Nz = 32.17405) and mass = W / 32.174.
  - engine (engine='jsbsim', default since 2026-10-07): FGTurbine run phase of JSBSim 1.3.1, exact per frame
    (validated with JSBSim's mach / density altitude / sigma fed in, float64: |d thrust| 4e-11 lbf,
    |d N2| 7e-14 %; flying, throttle steps 10 s at 3 alt x 3 KCAS: thrust within 0.27 %, |d KCAS| at 10 s <= 0.13,
    legacy 14 kt). What the old model missed:
      * the match physics loads the engine from the jsbsim package's engine/ directory, NOT the aircraft's Engines/
        folder (FGFDMExec(None), as the official env and our dogfight.sim.aircraft): Aero-Matic F100, idle N2 53 %,
        bypass 0.4, no bleed, MilThrust 2-3 % higher. Read from the jsbsim package (ENGINE_XML_JSBSIM).
      * throttle-pos = 2 x cmd; above 1 it is the afterburner command, which acts IMMEDIATELY
        (augmethod 2: thrust += (AugThrust - thrust) x (pos - 1)); the core N2 seeks 53 + 47 x min(pos, 1) at
        FGSpoolUp rates 26.47 / den (up) and 3 x that (down) %/s, den = 1 + 3 (1 - min(1, N2norm + 0.1))^3 + 1 - sigma
        (100 -> 53 % in ~1.2 s, 53 -> 100 % in ~3.3 s at 15 kft); thrust = idle + (17800 - idle) x MilThrust x N2norm^2.
      * after a reset N2 = 100 % (propulsion/set-running -1 runs the engine to steady state at throttle 1), and the
        jsbsim order's derivative-only first step has thrust 0 (the host constructor's run() precedes set-running).
    engine='legacy': the official-folder tables with one first-order 1 s lag over throttle 0..2 including the
    afterburner (the pre-10-07 model, bit for bit): 3 s after a chop 5.5 kt fast, 4 s after AB 5.2 kt slow.
  - mass / inertia / CG: tanks locked full (tournament host): constant 30,584 lb with the
    JSBSim full-tank inertia and CG; fuel_lock=False restores the old refuel growth (weight_lbs)
  - gear retracted at init (tournament host); gear_up=False restores the old gear-down model
  - FCS component dt = 1/120 while called once per 1/60 step (measured: JSBSim behaves this way)
  - FCS components (kinematic='jsbsim', default since 2026-10-07): FGKinematic as JSBSim 1.3.1 runs it - each traverse
    interval has its own time (TEF -1 <-> 0 instant, 0 <-> 1 at 1/3 per s, i.e. 0.167 per s of flight at the 1/120 dt;
    the old single rate over the whole traverse moved it 2x too fast and took 18 frames for the transonic -0.1) and
    DoScale (input x last detent: the speedbrake goes to 60 deg, not 1); aerosurface_scale <domain>; the FGFCS tie that
    makes a write of fcs/speedbrake-pos-deg set fcs/speedbrake-pos-rad, which the aerodynamics read (before: never
    written = 0, so the deep-stall speedbrake, alpha >= 53 deg, never acted). Validation: every
    kinematic component replayed per frame against JSBSim (float64) |d| <= 9e-19; flying from JSBSim's state, TEF
    equal to JSBSim to 1e-4 at 0.33 / 0.67 / 1.0 s (legacy 0.06-0.17 off); speedbrake out 2.5 s: attitude 0.03 deg,
    KCAS 0.05 kt (legacy 3.4 deg, 7.1 kt). kinematic='legacy': the pre-R3 components bit for bit.
Units inside: ft, slug, s, rad (JSBSim's), converted at the edges.

Execution order (order='jsbsim', default since 2026-10-07): one step() = one FGFDMExec::Run() in JSBSim's model order
  1. Propagate  - integrate with the derivatives the PREVIOUS frame computed (JSBSim F-16 defaults: rotational rate
                  and attitude rectangular Euler, velocity Adams-Bashforth 2 in the inertial (here NED) frame, position
                  Adams-Bashforth 3 on the velocity BEFORE this frame's update; every right-hand side from the old state)
  2. FCS        - reads Propagate's properties fresh (attitude, u/v/w) but Auxiliary's from the previous frame
                  (alpha, mach, vc, vg, pqr-aero, n-pilot)
  3. Auxiliary  - alpha, qbar, mach, ... from the new state; n-pilot from the previous frame's accelerations at the
                  EYEPOINT (f16.xml z = 29.5 in; the old order used the pilot point mass, z = 0)
  4. Propulsion, aerodynamics, forces; 5. Accelerations -> derivatives stored for the next Propagate.
  So a command acts on the state one frame later, as in JSBSim (the old order reacted 16.7 ms early: pitch-rate peak
  17.7 vs 19.7 deg/s). The first step after a reset only computes derivatives (= JSBSim's RunIC), and a reset row
  restarts its FCS like a new FGFDMExec (all outputs and PID memories 0), so it flies exactly like a fresh batch.
  The jsbsim order also uses Jxz = -J13 (MASS_TABLE holds JSBSim's matrix element; the legacy sign was wrong).
  Gate (state injected from JSBSim 1.3.1): step responses within 0.07 % of the
  peak rate per frame (legacy 11-16 % in pitch); 10 Hz random 21-bin sticks, 6 s, 3 alt x 3 KCAS: attitude error
  median 0.13 deg, p90 1.0 deg (legacy 6.0 / 19.9 deg).
order='legacy' is the pre-10-07 step (FCS, forces, semi-implicit integration, aux in one frame), bit for bit.
"""
import math
import os
import xml.etree.ElementTree as ET

import torch

def _jsbsim_root():
    """The aircraft and engine definitions JSBSim itself flies: the ones bundled with the jsbsim Python package
    (FGFDMExec(None)), identical to the tournament's official f16.xml. Override with DOGFIGHT_JSBSIM_ROOT."""
    env = os.environ.get("DOGFIGHT_JSBSIM_ROOT")
    if env:
        return env
    import jsbsim
    return jsbsim.get_default_root_dir()


JSBSIM_ROOT = _jsbsim_root()
F16_XML = os.path.join(JSBSIM_ROOT, "aircraft", "f16", "f16.xml")
ENGINE_XML = os.path.join(JSBSIM_ROOT, "aircraft", "f16", "Engines", "F100-PW-229.xml")   # engine='legacy' only
# what JSBSim 1.3.1 actually loads for FGFDMExec(None): jsbsim/engine/F100-PW-229.xml
ENGINE_XML_JSBSIM = os.path.join(JSBSIM_ROOT, "engine", "F100-PW-229.xml")
ENGINES = ("jsbsim", "legacy")
ENGINE = "jsbsim"                      # module default for F16Batch(engine=None)
RHO_SL = 2116.22 / (1716.56 * 518.67)  # sea-level density of atmos() (DensityRatio = rho / rho_SL)

G_FT = 32.174                          # JSBSim SLgravity: n-pilot normalisation and mass = W / g (both earths)
EARTHS = ("jsbsim", "legacy")
EARTH = "jsbsim"                       # module default for F16Batch(earth=None)
R_GEOPOT_FT = 6356766.0 / 0.3048       # FGStandardAtmosphere's earth radius for the geopotential altitude
MATCH_LAT_DEG = 25.33                  # host sample round (dogfight.sim.match.REF_LAT); 24 vs 25.33: 0.003 ft/s^2


def _normal_gravity_sl_ft(lat_deg):
    """WGS84 normal gravity (Somigliana) at sea level, ft/s^2: gravitation + the centrifugal part of the earth's spin."""
    s2 = math.sin(math.radians(lat_deg)) ** 2
    return 9.7803253359 * (1.0 + 0.00193185265241 * s2) / math.sqrt(1.0 - 0.00669437999013 * s2) / 0.3048


G_SL_EFF = _normal_gravity_sl_ft(MATCH_LAT_DEG)
G_FREE_AIR = 3.086e-6                  # 1/s^2: free-air gradient (ft/s^2 per ft)


def gravity_ft(h_ft):
    """earth='jsbsim': the vertical gravity JSBSim's aircraft feels at geometric altitude h (float or tensor), ft/s^2.
    Matches JSBSim 1.3.1's accelerations/gravity-ft_sec2 minus the centrifugal term (32.1780 - 0.0928 at 10 kft)."""
    return G_SL_EFF - G_FREE_AIR * h_ft


DT = 1.0 / 60.0
DT_FCS = 1.0 / 120.0
W0_LBS, W_MAX_LBS, W_RATE = 20630.0, 30584.0, 95.0
GEAR_UP, FUEL_LOCK = True, True        # the match host (2026-10-05); False/False = the physics before that
# JSBSim mass properties along the refuel (dogfight.sim.aircraft, thr 0.8): weight lbs, Ixx, Iyy, Izz, J13 (slug ft^2,
# JSBSim's inertia/ixz-slugs_ft2 = matrix element J13 = -Jxz: the jsbsim order negates it, the legacy step did not),
# CG x, z (in, structural frame). Interpolated on weight every step (until 10-05: Iyy grew 16x too fast, CG was fixed
# though refuel moves it 5.7 in aft by 120 s).
MASS_TABLE = ((20630.0, 12289.0, 57108.0, 67072.0, -1060.0, -191.9, -3.57),
              (23317.0, 14798.0, 57324.0, 69680.0, -1047.0, -189.9, -3.7),
              (25880.0, 17191.0, 57499.0, 72136.0, -1037.0, -188.3, -3.9),
              (30583.0, 21589.0, 57774.0, 76592.0, -973.0, -186.2, -4.7))
I0 = (12288.75, 57107.52, 67072.31, -1059.86)          # slug ft^2 at W0 (JSBSim)
I1 = (13150.0, 57107.52 * 1.016, 67072.31 * 1.013, -1059.86)   # rough at W0 + 922 lb (only ixx measured)
CG_IN = (-191.9, 0.0, -3.57)
AERORP_IN = (-189.5, 0.0, 3.9)
PILOT_IN = (-336.2, 0.0, 0.0)          # pilot point mass (legacy order measured n-pilot here)
EYEPOINT_IN = (-336.2, 0.0, 29.5)      # f16.xml EYEPOINT: where JSBSim's FGAuxiliary measures n-pilot
ORDERS = ("jsbsim", "legacy")
ORDER = "jsbsim"                       # module default for F16Batch(order=None)


# ---------------------------------------------------------------- tables and functions
class Table:
    def __init__(self, el, dev, dt):
        self.vars = [(iv.get("lookup", "row"), iv.text.strip()) for iv in el.findall("independentVar")]
        rows = [list(map(float, ln.split())) for ln in el.find("tableData").text.strip().splitlines() if ln.strip()]
        if len(self.vars) == 1:
            self.x = torch.tensor([r[0] for r in rows], device=dev, dtype=dt)
            self.y = torch.tensor([r[1] for r in rows], device=dev, dtype=dt)
        else:
            self.cols = torch.tensor(rows[0], device=dev, dtype=dt)
            self.rows = torch.tensor([r[0] for r in rows[1:]], device=dev, dtype=dt)
            self.z = torch.tensor([r[1:] for r in rows[1:]], device=dev, dtype=dt)

    @staticmethod
    def _idx(grid, v):
        v = v.clamp(grid[0], grid[-1])
        i = torch.searchsorted(grid, v.contiguous()).clamp(1, len(grid) - 1)
        f = (v - grid[i - 1]) / (grid[i] - grid[i - 1])
        return i, f

    def __call__(self, P):
        if len(self.vars) == 1:
            i, f = self._idx(self.x, P[self.vars[0][1]])
            return self.y[i - 1] + f * (self.y[i] - self.y[i - 1])
        rv = [n for k, n in self.vars if k == "row"][0]
        cv = [n for k, n in self.vars if k == "column"][0]
        i, fi = self._idx(self.rows, P[rv])
        j, fj = self._idx(self.cols, P[cv])
        z00, z01 = self.z[i - 1, j - 1], self.z[i - 1, j]
        z10, z11 = self.z[i, j - 1], self.z[i, j]
        return (z00 * (1 - fi) * (1 - fj) + z01 * (1 - fi) * fj + z10 * fi * (1 - fj) + z11 * fi * fj)


class Expr:
    """JSBSim <function> body: product / sum / difference / quotient / sin / cos / abs / value / property / table."""

    def __init__(self, el, dev, dt):
        self.tag = el.tag
        if el.tag == "property":
            self.name = el.text.strip()
        elif el.tag == "value":
            self.v = float(el.text)
        elif el.tag == "table":
            self.t = Table(el, dev, dt)
        else:
            self.kids = [Expr(c, dev, dt) for c in el if c.tag != "description"]

    def __call__(self, P):
        t = self.tag
        if t == "property":
            if self.name not in P:
                MISSING.add(self.name)
                return 0.0
            return P[self.name]
        if t == "value":
            return self.v
        if t == "table":
            return self.t(P)
        vals = [k(P) for k in self.kids]
        if t in ("function", "product"):
            out = vals[0]
            for v in vals[1:]:
                out = out * v
            return out
        if t == "sum":
            out = vals[0]
            for v in vals[1:]:
                out = out + v
            return out
        if t == "difference":
            return vals[0] - vals[1]
        if t == "quotient":
            return vals[0] / vals[1]
        if t == "sin":
            return torch.sin(vals[0])
        if t == "cos":
            return torch.cos(vals[0])
        if t == "abs":
            return torch.abs(vals[0])
        raise ValueError(f"unsupported function element {t}")


def _num_or_prop(txt):
    txt = txt.strip()
    try:
        return float(txt)
    except ValueError:
        return txt


MISSING = set()     # properties read before anything wrote them (they evaluate to 0): fidelity diagnostics


def _get(P, ref, like):
    if isinstance(ref, float):
        return torch.full_like(like, ref)
    neg = ref.startswith("-")
    key = ref[1:] if neg else ref
    if key in P:
        v = P[key]
    else:
        MISSING.add(key)
        v = torch.zeros_like(like)
    return -v if neg else v


# ---------------------------------------------------------------- FCS components
class Component:
    def __init__(self, el, dev, dt):
        self.type, self.name = el.tag, el.get("name")
        self.inputs = [i.text.strip() for i in el.findall("input")]
        self.output = el.find("output").text.strip() if el.find("output") is not None else None
        c = el.find("clipto")
        self.clip = (float(c.find("min").text), float(c.find("max").text)) if c is not None else None
        if self.type in ("pure_gain",):
            self.gain = float(el.find("gain").text)
        if self.type == "scheduled_gain":
            self.table = Table(el.find("table"), dev, dt)
        if self.type == "aerosurface_scale":
            r = el.find("range")
            self.rmin, self.rmax = float(r.find("min").text), float(r.find("max").text)
        if self.type == "switch":
            d = el.find("default")
            self.default = _num_or_prop(d.get("value"))
            self.tests = []
            for t in el.findall("test"):
                conds = [ln.split() for ln in (t.text or "").strip().splitlines() if ln.strip()]
                self.tests.append((t.get("logic", "AND"), _num_or_prop(t.get("value")), conds))
        if self.type == "pid":
            self.kp, self.ki, self.kd = (float(el.find(k).text) for k in ("kp", "ki", "kd"))
            tr = el.find("trigger")
            self.trigger = tr.text.strip() if tr is not None else None
        if self.type == "aerosurface_scale":         # <domain> (JSBSim FGGain InMin / InMax, default -1 / +1)
            d = el.find("domain")
            self.dmin, self.dmax = (float(d.find("min").text), float(d.find("max").text)) if d is not None else (-1.0, 1.0)
            if el.find("zero_centered") is not None or el.find("gain") is not None:
                raise NotImplementedError(f"aerosurface_scale {self.name}: zero_centered / gain not modelled")
        if self.type == "kinematic":
            st = [(float(s.find("position").text), float(s.find("time").text)) for s in el.find("traverse")]
            self.settings = st
            # JSBSim FGKinematic: detents, the time of each interval (TransitionTimes[i] = detents[i-1] -> detents[i];
            # the first setting's time is unused) and DoScale (input x last detent unless <noscale/>)
            self.detents, self.ttimes = [p for p, _ in st], [t for _, t in st]
            if len(st) < 2 or any(b <= a for a, b in zip(self.detents, self.detents[1:])):
                raise ValueError(f"kinematic {self.name}: needs >= 2 ascending detents, got {self.detents}")
            self.scale = 1.0 if el.find("noscale") is not None else self.detents[-1]
            tt = lambda v: torch.tensor(v, device=dev, dtype=dt)
            self.k_lo, self.k_hi = tt(self.detents[:-1]), tt(self.detents[1:])
            self.k_zero = torch.tensor([t <= 0.0 for t in self.ttimes[1:]], device=dev)
            self.k_rate = tt([(b - a) / t if t > 0.0 else 1.0
                              for a, b, t in zip(self.detents, self.detents[1:], self.ttimes[1:])])
        if self.type == "fcs_function":
            self.fn = Expr(el.find("function"), dev, dt)

    def kinematic_step(self, x, pos, dt):
        """JSBSim 1.3.1 FGKinematic::Run (not trimming): input x (scaled by DoScale, constrained to the detents) is
        approached from pos for dt seconds, interval by interval: an interval with time 0 jumps straight to the input
        (even past later intervals, as JSBSim does), otherwise it moves at (detent span / time). f16.xml TEF
        (-1 / 0 / +1 with 3 / 0 / 3 s): -1 <-> 0 instant, 0 <-> 1 at 1/3 per s (the pre-R3 single rate was 2/3 per s)."""
        d = self.detents
        inp = (x * self.scale if self.scale != 1.0 else x).clamp(d[0], d[-1])
        if len(d) == 2:
            # one interval = one pass of JSBSim's loop, written as the pre-R3 formula: bit-identical to it for scale 1
            # (arrival gives pos + (inp - pos) instead of JSBSim's inp: at most an ulp)
            step = (d[1] - d[0]) / self.ttimes[1] * dt if self.ttimes[1] > 0.0 else 1e9 * dt
            return pos + (inp - pos).clamp(-step, step)
        dt0 = torch.full_like(pos, dt)
        last = len(d) - 2
        for p in range(last + 1):                    # each pass ends the move or crosses into the next interval
            down = inp < pos
            j = None                                 # interval of pos (JSBSim's ind - 1): ties go the way of motion
            for k in range(1, len(d) - 1):
                jk = torch.where(down, pos > d[k], pos >= d[k])
                j = jk.long() if j is None else j + jk
            lo, hi, zero, rate = self.k_lo[j], self.k_hi[j], self.k_zero[j], self.k_rate[j]
            if p > 0:
                zero = zero & (dt0 > 0)              # out of time: JSBSim's loop has ended
            budget = rate * dt0
            this = torch.minimum(torch.maximum(inp, lo), hi)
            delta = this - pos
            reach = budget >= delta.abs()
            new = torch.where(zero, inp, torch.where(reach, this, pos + torch.minimum(torch.maximum(delta, -budget),
                                                                                         budget)))
            if p < last:
                dt0 = torch.where(reach & ~zero, dt0 - delta.abs() / rate, torch.zeros_like(dt0))
            pos = new                                # rows already at the input are unchanged by a pass
        return pos


# JSBSim FGFCS ties each surface's -pos-rad / -pos-deg to one value: writing either sets both (SetDePos, SetSpdBrkPos,
# ...). f16.xml writes fcs/speedbrake-pos-deg and its aerodynamics read fcs/speedbrake-pos-rad (CDDsb, CLDsb, CmDsb,
# ...): without the tie the GPU read 0 (MISSING) and the deep-stall speedbrake never acted.
_SURF = ("elevator", "left-aileron", "right-aileron", "rudder", "flap", "speedbrake", "spoiler")
FCS_TIES = {**{f"fcs/{s}-pos-deg": (f"fcs/{s}-pos-rad", math.pi / 180.0) for s in _SURF},
            **{f"fcs/{s}-pos-rad": (f"fcs/{s}-pos-deg", 180.0 / math.pi) for s in _SURF}}
KINEMATICS = ("jsbsim", "legacy")
KINEMATIC = "jsbsim"                   # module default for F16Batch(kinematic=None)


class FCS:
    def __init__(self, root, dev, dt, kinematic="jsbsim"):
        """kinematic='jsbsim': FGKinematic detents / interval times / DoScale, aerosurface_scale <domain>, the FGFCS
        deg/rad surface ties. 'legacy': the pre-R3 components bit for bit (one rate over the whole traverse, no
        DoScale, domain and ties ignored)."""
        if kinematic not in KINEMATICS:
            raise ValueError(f"FCS kinematic={kinematic!r}: one of {KINEMATICS}")
        self.kinematic = kinematic
        self.comps = []
        for ch in root.find("flight_control").findall("channel"):
            for el in ch:
                if el.tag in ("pure_gain", "summer", "switch", "scheduled_gain", "pid", "kinematic",
                              "aerosurface_scale", "fcs_function"):
                    self.comps.append(Component(el, dev, dt))
        outs = {c.output for c in self.comps if c.output}
        self.ties = {} if kinematic == "legacy" else {k: v for k, v in FCS_TIES.items() if k in outs}

    def run(self, P, S):
        """P: property dict (tensors, updated in place). S: per-component state dict."""
        like = P["aero/alpha-rad"]
        exact = self.kinematic == "jsbsim"
        for c in self.comps:
            ins = [_get(P, i, like) for i in c.inputs]
            x = ins[0] if ins else None
            t = c.type
            if t == "pure_gain":
                y = x * c.gain
            elif t == "summer":
                y = sum(ins)
            elif t == "scheduled_gain":
                y = x * c.table(P)
            elif t == "aerosurface_scale":
                if exact and (c.dmin, c.dmax) != (-1.0, 1.0):        # FGGain zero-centred scale with a domain
                    neg = x / c.dmin * c.rmin if c.dmin != 0.0 else torch.zeros_like(x)
                    y = torch.where(x >= 0, x / c.dmax * c.rmax, neg)
                else:
                    y = torch.where(x >= 0, x * c.rmax, -x * c.rmin)
            elif t == "fcs_function":
                y = c.fn(P)
                y = y if torch.is_tensor(y) else torch.full_like(like, y)
            elif t == "switch":
                y = _get(P, c.default, like)
                done = torch.zeros_like(like, dtype=torch.bool)
                for logic, val, conds in c.tests:
                    m = None
                    for prop, op, rhs in conds:
                        a = _get(P, prop, like)
                        b = _get(P, _num_or_prop(rhs), like)
                        r = {"lt": a < b, "gt": a > b, "le": a <= b, "ge": a >= b, "eq": a == b, "ne": a != b,
                             "==": a == b, "!=": a != b}[op]
                        m = r if m is None else (m & r if logic == "AND" else m | r)
                    if m is None:
                        continue
                    take = m & ~done
                    y = torch.where(take, _get(P, val, like), y)
                    done = done | m
            elif t == "pid":
                key = c.name
                prev = S.get(key + "/prev", x)
                integ = S.get(key + "/i", torch.zeros_like(x))
                trig = P[c.trigger] if c.trigger and c.trigger in P else torch.zeros_like(x)
                hold = trig.abs() >= 1e-6                     # JSBSim FGPID: non-zero trigger = no integration
                integ = torch.where(hold, integ, integ + c.ki * DT_FCS * x)
                integ = torch.where(trig < 0, torch.zeros_like(integ), integ)
                y = c.kp * x + integ + c.kd * (x - prev) / DT_FCS
                S[key + "/prev"], S[key + "/i"] = x, integ
            elif t == "kinematic":
                key = c.name
                # JSBSim FGKinematic starts each run from the CURRENT value of its output property. In the yaw channel
                # fcs/yaw-load-pid writes fcs/rudder-pos-norm earlier in the same pass, so the rudder starts from the
                # damper output every frame and moves at most rate*dt (0.042) toward the pilot's command: the match
                # model's rudder barely follows the stick. Keeping a private state here would give the GPU aircraft a rudder
                # authority JSBSim does not have.
                if c.output and c.output in P:
                    pos = P[c.output]
                else:
                    pos = S.get(key, torch.zeros_like(x))
                if exact:
                    pos = c.kinematic_step(x, pos, DT_FCS)
                else:                                # legacy: one rate over the whole traverse, no DoScale
                    (p0, _), (p1, t1) = c.settings[0], c.settings[-1]
                    rate = (p1 - p0) / max(t1, 1e-6) if t1 > 0 else 1e9
                    target = x.clamp(p0, p1)
                    pos = pos + (target - pos).clamp(-rate * DT_FCS, rate * DT_FCS)
                S[key] = pos
                y = pos
            else:
                raise ValueError(t)
            if c.clip:
                y = y.clamp(*c.clip)
            P[c.name] = y
            if c.output:
                P[c.output] = y
                if c.output in self.ties:
                    k, f = self.ties[c.output]
                    P[k] = y * f


# ---------------------------------------------------------------- the model
class F16Batch:
    def __init__(self, n, device="cuda", dtype=torch.float32, gear_up=GEAR_UP, fuel_lock=FUEL_LOCK, order=None,
                 engine=None, kinematic=None, earth=None):
        self.order = ORDER if order is None else order
        if self.order not in ORDERS:
            raise ValueError(f"F16Batch order={self.order!r}: one of {ORDERS}")
        self.earth = EARTH if earth is None else earth      # atmosphere + gravity (module docstring)
        if self.earth not in EARTHS:
            raise ValueError(f"F16Batch earth={self.earth!r}: one of {EARTHS}")
        self.engine = ENGINE if engine is None else engine
        if self.engine not in ENGINES:
            raise ValueError(f"F16Batch engine={self.engine!r}: one of {ENGINES}")
        self.kinematic = KINEMATIC if kinematic is None else kinematic
        if self.kinematic not in KINEMATICS:
            raise ValueError(f"F16Batch kinematic={self.kinematic!r}: one of {KINEMATICS}")
        # jsbsim order also fixes two constants the legacy step keeps (ablations may override these attributes):
        # MASS_TABLE's Ixz is JSBSim's inertia-matrix element J13 = -Jxz, but the rate equations want Jxz (+973 for the
        # F-16, Stevens-Lewis): the legacy sign was wrong (rdot 0.09 vs 0.21 rad/s^2 at p = 4.7, qdot off by
        # 0.2 rad/s^2 in fast rolls); n-pilot at the EYEPOINT (z = 29.5 in), not the pilot point mass (0.76 G apart
        # at p = 3 rad/s). Both checked against JSBSim's own pidot / n-pilot frame by frame.
        legacy = self.order == "legacy"
        self.ixz_sign = 1.0 if legacy else -1.0
        self.eye_in = PILOT_IN if legacy else EYEPOINT_IN
        self.n, self.dev, self.dt = n, torch.device(device), dtype
        self.gear = 0.0 if gear_up else 1.0            # gear command / position (0 = retracted)
        self.fuel_lock = fuel_lock
        root = ET.parse(F16_XML).getroot()
        m = root.find("metrics")
        self.S = float(m.find("wingarea").text)
        self.b = float(m.find("wingspan").text)
        self.c = float(m.find("chord").text)
        aero = root.find("aerodynamics")
        self.globals = [(f.get("name"), Expr(f, self.dev, dtype)) for f in aero.findall("function")]
        self.axes = {ax.get("name"): [Expr(f, self.dev, dtype) for f in ax.findall("function")]
                     for ax in aero.findall("axis")}
        self.fcs = FCS(root, self.dev, dtype, kinematic=self.kinematic)
        eng = ET.parse(ENGINE_XML if self.engine == "legacy" else ENGINE_XML_JSBSIM).getroot()
        self.milthrust = float(eng.find("milthrust").text)
        self.maxthrust = float(eng.find("maxthrust").text)
        tabs = {f.get("name"): Table(f.find("table"), self.dev, dtype) for f in eng.findall("function")}
        self.t_idle, self.t_mil, self.t_aug = tabs["IdleThrust"], tabs["MilThrust"], tabs["AugThrust"]
        self.tau_spool = 1.0                           # engine='legacy'
        num = lambda k, d: float(eng.find(k).text) if eng.find(k) is not None else d
        if self.engine == "jsbsim":                    # FGTurbine::Load (FGTurbine defaults where the file is silent)
            for k in ("N2SpoolUp", "N2SpoolDown", "Injection"):
                if k in tabs:
                    raise NotImplementedError(f"{ENGINE_XML_JSBSIM}: engine function {k} not modelled")
            if num("augmethod", 0.0) != 2 or num("augmented", 0.0) != 1 or num("injected", 0.0) != 0:
                raise NotImplementedError("gpusim engine='jsbsim' models an augmethod-2 afterburner, no injection")
            self.idlen2, self.maxn2 = num("idlen2", 60.0), num("maxn2", 100.0)
            self.n2f = self.maxn2 - self.idlen2
            delay = 90.0 / (num("bypassratio", 0.0) + 3.0)          # FGSpoolUp: %/s at full N2, sea level
            self.n2_up, self.n2_down = 1.0 * delay, 3.0 * delay     # default N2SpoolUp / N2SpoolDown factors
            self.bleed = num("bleed", 0.0)                           # BleedDemand (0 in the jsbsim file)
        t = lambda v: torch.tensor(v, device=self.dev, dtype=dtype)
        ft = lambda p: t([-(p[0] - CG_IN[0]) / 12.0, (p[1] - CG_IN[1]) / 12.0, -(p[2] - CG_IN[2]) / 12.0])
        self.r_aero, self.r_pilot = ft(AERORP_IN), ft(PILOT_IN)
        # constants built once (also lets a step be captured in a CUDA graph: no host->device copies inside step)
        self._mass_tab = torch.tensor(MASS_TABLE, device=self.dev, dtype=self.dt)
        self._g_ned = torch.tensor([0.0, 0.0, G_FT], device=self.dev, dtype=self.dt)
        self.r_thrust = ft((0.0, 0.0, 0.0))

    def _z(self):
        return torch.zeros(self.n, device=self.dev, dtype=self.dt)

    # state: pos_ned (ft, N x 3), uvw (ft/s), quat (w,x,y,z), pqr (rad/s), time (s); engine: n2 (%) and aug_on
    # (engine='jsbsim') or spool (0..2, engine='legacy')
    def reset(self, alt_ft, psi_rad, vt_fps, north_ft=None, east_ft=None, throttle=0.8):
        n = self.n
        z = self._z()
        self.pos = torch.stack([north_ft if north_ft is not None else z, east_ft if east_ft is not None else z,
                                -alt_ft], 1)
        self.uvw = torch.stack([vt_fps, z, z], 1)
        h = psi_rad / 2.0
        self.q = torch.stack([torch.cos(h), z, z, torch.sin(h)], 1)
        self.pqr = torch.zeros(n, 3, device=self.dev, dtype=self.dt)
        self.spool = torch.full((n,), 2.0 * throttle, device=self.dev, dtype=self.dt).clamp(0, 2)
        if self.engine == "jsbsim":   # set-running -1: steady state at throttle 1 (N2 = max), afterburner off
            self.n2 = torch.full((n,), self.maxn2, device=self.dev, dtype=self.dt)
            self.aug_on = torch.zeros(n, dtype=torch.bool, device=self.dev)
            self.spool = torch.ones_like(self.n2)           # diagnostic only (N2norm + afterburner command)
        self.time = z.clone()
        self.hist_fresh = torch.ones(n, dtype=torch.bool, device=self.dev)     # integrator histories restart
        self.ud1 = torch.zeros(n, 3, device=self.dev, dtype=self.dt)
        self.vn1 = torch.zeros(n, 3, device=self.dev, dtype=self.dt)
        self.vn2 = torch.zeros(n, 3, device=self.dev, dtype=self.dt)
        self.fcs_state = {"fcs/gear-control": torch.full((n,), self.gear, device=self.dev, dtype=self.dt)}
        self.P = {}
        self.cmd = torch.zeros(n, 4, device=self.dev, dtype=self.dt)
        self.cmd[:, 3] = throttle
        z3 = torch.zeros(n, 3, device=self.dev, dtype=self.dt)
        self.n_deriv = torch.zeros(n, dtype=torch.int32, device=self.dev)   # jsbsim order: derivative evaluations
        self.pqr_dot, self.acc_spec, self.vdot, self.vdot1 = z3.clone(), z3.clone(), z3.clone(), z3.clone()
        self._aux()
        self._reset_derivs(torch.ones(n, dtype=torch.bool, device=self.dev))

    def _reset_derivs(self, mask):
        """jsbsim order: the rows in mask have no derivatives yet (their next step only computes them, like JSBSim's
        RunIC) and read 1 G at the eyepoint until the first accelerations are published. Their FCS restarts like a new
        FGFDMExec: every component output 0 (gear at self.gear), PID integrators and previous inputs 0 (FGPID), so a
        row re-initialised by reset_where flies exactly like a brand-new F16Batch (the legacy order kept the last
        episode's FCS outputs for the first frame)."""
        if self.order != "jsbsim":
            return
        P, S = self.P, self.fcs_state
        for c in self.fcs.comps:
            gear = c.name == "fcs/gear-control"
            tie = self.fcs.ties.get(c.output, (None,))[0]            # FGFCS deg/rad twin of the output
            for k in {c.name, c.output, tie} - {None}:
                if k in P and torch.is_tensor(P[k]):
                    P[k] = torch.where(mask, torch.full_like(P[k], self.gear) if gear else torch.zeros_like(P[k]), P[k])
            keys = [c.name + "/prev", c.name + "/i"] if c.type == "pid" else ([c.name] if c.type == "kinematic" else [])
            for k in keys:
                v = S.get(k, torch.zeros_like(self.time))
                S[k] = torch.where(mask, torch.full_like(v, self.gear) if gear else torch.zeros_like(v), v)
        m1 = mask[:, None]
        z3 = torch.zeros_like(self.pqr_dot)
        one_g = torch.zeros_like(self.acc_spec)
        one_g[:, 2] = -G_FT
        self.n_deriv = torch.where(mask, torch.zeros_like(self.n_deriv), self.n_deriv)
        self.pqr_dot = torch.where(m1, z3, self.pqr_dot)
        self.acc_spec = torch.where(m1, one_g, self.acc_spec)
        self.vdot = torch.where(m1, z3, self.vdot)
        self.vdot1 = torch.where(m1, z3, self.vdot1)
        P = self.P
        P["accelerations/n-pilot-z-norm"] = torch.where(mask, -torch.ones_like(self.time),
                                                        P["accelerations/n-pilot-z-norm"])
        P["accelerations/n-pilot-y-norm"] = torch.where(mask, torch.zeros_like(self.time),
                                                        P["accelerations/n-pilot-y-norm"])

    def sanitize(self, bad):
        """Rows with a non-finite state (a departed airframe): zero the stored derivatives / histories and restart them,
        so the NaN does not come back from the next Propagate (the caller sanitises pos / uvw / pqr / q)."""
        if (self.order != "jsbsim" and self.engine != "jsbsim") or not bool(bad.any()):
            return
        if self.engine == "jsbsim":                          # N2 seeks with a NaN density ratio -> NaN
            self._reset_engine(bad)
        if self.order != "jsbsim":
            return
        for k in ("pqr_dot", "acc_spec", "vdot", "vdot1", "vn1", "vn2"):
            setattr(self, k, torch.nan_to_num(getattr(self, k), nan=0.0, posinf=0.0, neginf=0.0))
        self._reset_derivs(bad)                              # also clears the FCS state (NaN after a departure)
        self._aux()                                          # the next FCS reads these: recompute from the clean state

    def _reset_engine(self, mask):
        """engine='jsbsim': rows in mask restart as after propulsion/set-running -1 (N2 = max, afterburner off)."""
        self.n2 = torch.where(mask, torch.full_like(self.n2, self.maxn2), self.n2)
        self.aug_on = self.aug_on & ~mask
        self.spool = torch.where(mask, torch.ones_like(self.spool), self.spool)

    def reset_where(self, mask, alt_ft, psi_rad, vt_fps, north_ft, east_ft, throttle=0.8):
        """Re-initialise the aircraft selected by mask (bool, N)."""
        z = self._z()
        h = psi_rad / 2.0
        self.pos = torch.where(mask[:, None], torch.stack([north_ft, east_ft, -alt_ft], 1), self.pos)
        self.uvw = torch.where(mask[:, None], torch.stack([vt_fps, z, z], 1), self.uvw)
        self.q = torch.where(mask[:, None], torch.stack([torch.cos(h), z, z, torch.sin(h)], 1), self.q)
        self.pqr = torch.where(mask[:, None], torch.zeros_like(self.pqr), self.pqr)
        if self.engine == "jsbsim":
            self._reset_engine(mask)
        else:
            self.spool = torch.where(mask, torch.full_like(self.spool, 2.0 * throttle), self.spool)
        self.time = torch.where(mask, z, self.time)
        self.hist_fresh = self.hist_fresh | mask
        for k, v in list(self.fcs_state.items()):
            init = torch.full_like(v, self.gear) if k == "fcs/gear-control" else torch.zeros_like(v)
            self.fcs_state[k] = torch.where(mask, init, v)
        for c in self.fcs.comps:                     # kinematics start from their output property (see FCS.run)
            if c.type == "kinematic" and c.output and c.output in self.P:
                v = self.P[c.output]
                init = torch.full_like(v, self.gear) if c.name == "fcs/gear-control" else torch.zeros_like(v)
                self.P[c.output] = torch.where(mask, init, v)
                tie = self.fcs.ties.get(c.output, (None,))[0]
                if tie in self.P:
                    self.P[tie] = torch.where(mask, init, self.P[tie])
        self._aux()
        self._reset_derivs(mask)

    # ---- kinematics helpers
    def dcm_bn(self):
        """body -> NED (N x 3 x 3) from the quaternion."""
        w, x, y, z = self.q.unbind(1)
        return torch.stack([
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1),
        ], 1)

    def euler(self):
        w, x, y, z = self.q.unbind(1)
        phi = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        theta = torch.asin((2 * (w * y - x * z)).clamp(-1, 1))
        psi = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return phi, theta, psi

    def gravity_ned(self):
        """Gravity in NED (ft/s^2) at the current altitude: (N x 3) for earth='jsbsim', the constant (3,) for 'legacy'."""
        if self.earth == "legacy":
            return self._g_ned
        gz = gravity_ft(-self.pos[:, 2])
        z = torch.zeros_like(gz)
        return torch.stack([z, z, gz], 1)

    @staticmethod
    def atmos(h_ft, geopotential=False):
        """US standard atmosphere (T R, P psf, rho slug/ft^3, a ft/s) at geometric altitude h_ft. geopotential=True
        (earth='jsbsim'): on h R / (R + h) as JSBSim's FGStandardAtmosphere; False: on h itself (the pre-review GPU)."""
        h = h_ft.clamp(-1000.0, 60000.0)
        if geopotential:
            h = h * R_GEOPOT_FT / (R_GEOPOT_FT + h)
        trop = h < 36089.0
        T = torch.where(trop, 518.67 - 0.00356616 * h, torch.full_like(h, 389.97))
        P = torch.where(trop, 2116.22 * (T / 518.67) ** 5.2559,
                        472.68 * torch.exp(-(h - 36089.0) / 20806.0))
        rho = P / (1716.56 * T)
        a = torch.sqrt(1.4 * 1716.56 * T)
        return T, P, rho, a

    def _aux(self):
        P = self.P
        u, v, w = self.uvw.unbind(1)
        vt = torch.sqrt(u * u + v * v + w * w).clamp_min(1.0)
        alt = -self.pos[:, 2]
        T, Pa, rho, a = self.atmos(alt, self.earth == "jsbsim")
        mach = vt / a
        qc = Pa * ((1 + 0.2 * mach * mach) ** 3.5 - 1.0)
        vc = 1116.45 * torch.sqrt((5.0 * ((qc / 2116.22 + 1.0) ** (2.0 / 7.0) - 1.0)).clamp_min(0.0))
        phi, theta, psi = self.euler()
        P.update({
            "aero/alpha-rad": torch.atan2(w, u), "aero/beta-rad": torch.asin((v / vt).clamp(-1, 1)),
            "aero/qbar-psf": 0.5 * rho * vt * vt, "velocities/mach": mach, "velocities/vt-fps": vt,
            "velocities/vc-kts": vc * 0.592484, "velocities/vc-fps": vc,
            "velocities/vg-fps": torch.sqrt(u * u + v * v), "aero/bi2vel": self.b / (2 * vt),
            "velocities/u-fps": u, "velocities/v-fps": v, "velocities/w-fps": w,
            "aero/ci2vel": self.c / (2 * vt), "velocities/p-aero-rad_sec": self.pqr[:, 0],
            "velocities/q-aero-rad_sec": self.pqr[:, 1], "velocities/r-aero-rad_sec": self.pqr[:, 2],
            "metrics/Sw-sqft": self.S, "metrics/bw-ft": self.b, "metrics/cbarw-ft": self.c,
            "aero/h_b-mac-ft": alt / self.b, "gear/gear-pos-norm": torch.full_like(alt, self.gear),
            "attitude/pitch-rad": theta, "attitude/roll-rad": phi, "attitude/phi-rad": phi,
            "atmosphere/density-altitude": alt, "atmosphere/rho": rho,
        })
        P["aero/alpha-deg"] = P["aero/alpha-rad"] * 57.29578
        P["aero/beta-deg"] = P["aero/beta-rad"] * 57.29578
        for k in ("fcs/pitch-trim-cmd-norm", "fcs/roll-trim-cmd-norm", "fcs/yaw-trim-cmd-norm", "fcs/fbw-override",
                  "fcs/hook-engage", "fcs/canopy-engage", "fcs/speedbrake-cmd-norm", "fcs/steer-cmd-norm",
                  "fcs/alpha-norm"):
            P.setdefault(k, torch.zeros_like(alt))
        # gear command and position must agree (self.gear): before 10-05 the command defaulted to 0 while the position
        # was 1, so fcs/gear-control retracted it and CDgear vanished (807 vs 673 KCAS after 40 s at thr 0.8)
        P.setdefault("gear/gear-cmd-norm", torch.full_like(alt, self.gear))
        P.setdefault("accelerations/n-pilot-z-norm", -torch.ones_like(alt))
        P.setdefault("accelerations/n-pilot-y-norm", torch.zeros_like(alt))

    def _mass_props(self, W):
        """(ixx, iyy, izz, ixz, cg_x_in, cg_z_in) per aircraft, linear in weight between MASS_TABLE rows."""
        tab = self._mass_tab
        w = W.clamp(tab[0, 0], tab[-1, 0])
        i = torch.searchsorted(tab[:, 0].contiguous(), w.contiguous()).clamp(1, tab.shape[0] - 1)
        lo, hi = tab[i - 1], tab[i]
        f = ((w - lo[:, 0]) / (hi[:, 0] - lo[:, 0]))[:, None]
        v = lo[:, 1:] + f * (hi[:, 1:] - lo[:, 1:])
        return v.unbind(1)

    def weight_lbs(self):
        if self.fuel_lock:
            return torch.full_like(self.time, W_MAX_LBS)
        return (W0_LBS + W_RATE * self.time).clamp(max=W_MAX_LBS)

    def step(self, cmd):
        """cmd: N x 4 (aileron, elevator, rudder in [-1, 1], throttle in [0, 1]). Advances 1/60 s."""
        if self.order == "legacy":
            return self._step_legacy(cmd)
        P = self.P
        self.cmd = cmd
        self._propagate()                                    # 1. Propagate (previous frame's derivatives)
        phi, theta, _ = self.euler()                         # 2. FCS: Propagate's properties fresh, Auxiliary's old
        u, v, w = self.uvw.unbind(1)
        P.update({"attitude/pitch-rad": theta, "attitude/roll-rad": phi, "attitude/phi-rad": phi,
                  "velocities/u-fps": u, "velocities/v-fps": v, "velocities/w-fps": w})
        P["fcs/aileron-cmd-norm"], P["fcs/elevator-cmd-norm"] = cmd[:, 0], cmd[:, 1]
        P["fcs/rudder-cmd-norm"], P["fcs/throttle-cmd-norm"] = cmd[:, 2], cmd[:, 3]
        self.fcs.run(P, self.fcs_state)
        self._aux()                                          # 3. Auxiliary on the new state
        W = self.weight_lbs()
        ixx, iyy, izz, j13, cgx, cgz = self._mass_props(W)
        ixz = self.ixz_sign * j13                            # product of inertia (Stevens-Lewis Jxz) = -J13
        eye = self.eye_in
        rp = torch.stack([-(eye[0] - cgx) / 12.0, torch.zeros_like(cgx), -(eye[2] - cgz) / 12.0], 1)
        a_pilot = (self.acc_spec + torch.cross(self.pqr_dot, rp, dim=1)          # previous accelerations, current pqr
                   + torch.cross(self.pqr, torch.cross(self.pqr, rp, dim=1), dim=1))
        P["accelerations/n-pilot-z-norm"] = torch.where(self.n_deriv > 0, a_pilot[:, 2] / G_FT,
                                                        P["accelerations/n-pilot-z-norm"])
        P["accelerations/n-pilot-y-norm"] = torch.where(self.n_deriv > 0, a_pilot[:, 1] / G_FT,
                                                        P["accelerations/n-pilot-y-norm"])
        Fb, Mb = self._forces(cmd, cgx, cgz)                 # 4. propulsion, aerodynamics
        mass = W / G_FT                                      # 5. accelerations -> next Propagate
        p, q, r = self.pqr.unbind(1)
        Lm, Mm, Nm = Mb.unbind(1)
        gam = ixx * izz - ixz * ixz
        pdot = (izz * (Lm + ixz * p * q - (izz - iyy) * q * r) + ixz * (Nm - ixz * q * r - (iyy - ixx) * p * q)) / gam
        qdot = (Mm - (ixx - izz) * p * r - ixz * (p * p - r * r)) / iyy
        rdot = (ixz * (Lm + ixz * p * q - (izz - iyy) * q * r) + ixx * (Nm - ixz * q * r - (iyy - ixx) * p * q)) / gam
        self.pqr_dot = torch.stack([pdot, qdot, rdot], 1)
        self.acc_spec = Fb / mass[:, None]
        self.vdot = torch.einsum("nij,nj->ni", self.dcm_bn(), self.acc_spec) + self.gravity_ned()  # inertial (NED)
        self.n_deriv = (self.n_deriv + 1).clamp(max=2)
        self.time = self.time + DT

    def _forces(self, cmd, cgx, cgz):
        """Aerodynamic + thrust force (body, lbf) and moment about the CG (ft lbf); spools the engine one frame."""
        P = self.P
        for name, f in self.globals:
            P[name] = f(P)
        F = {ax: sum(f(P) for f in fs) for ax, fs in self.axes.items()}
        al, be = P["aero/alpha-rad"], P["aero/beta-rad"]
        ca, sa, cb, sb = torch.cos(al), torch.sin(al), torch.cos(be), torch.sin(be)
        D, Sd, L = F["DRAG"], F["SIDE"], F["LIFT"]
        Fa = torch.stack([-D * ca * cb - Sd * ca * sb + L * sa, -D * sb + Sd * cb, -D * sa * cb - Sd * sa * sb - L * ca], 1)
        r_aero = torch.stack([-(AERORP_IN[0] - cgx) / 12.0, torch.zeros_like(cgx), -(AERORP_IN[2] - cgz) / 12.0], 1)
        Ma = torch.stack([F["ROLL"], F["PITCH"], F["YAW"]], 1) + torch.cross(r_aero, Fa, dim=1)
        thrust = self._engine(cmd, off=self.n_deriv == 0)   # derivative-only step: engine not running yet
        P["diag/drag-lbs"], P["diag/lift-lbs"], P["diag/thrust-lbs"] = D, L, thrust
        self.thrust = thrust
        z = torch.zeros_like(thrust)
        Ft = torch.stack([thrust, z, z], 1)
        Mt = torch.cross(torch.stack([cgx / 12.0, torch.zeros_like(cgx), cgz / 12.0], 1), Ft, dim=1)
        return Fa + Ft, Ma + Mt

    def _engine(self, cmd, off=None):
        """Thrust (lbf) of this frame; advances the engine one frame. Reads Auxiliary's mach / density-altitude / rho of
        this frame (JSBSim runs Propulsion after Auxiliary). off (engine='jsbsim'): rows whose engine is not running
        yet (thrust 0, N2 held): the jsbsim order's derivative-only step = the host constructor's run()."""
        P = self.P
        if self.engine == "legacy":    # throttle-pos 0..2 (2 x cmd), 1 s lag; 0..1 idle->mil (squared), 1..2 mil->aug
            tgt = (2.0 * cmd[:, 3]).clamp(0, 2)
            self.spool = self.spool + (tgt - self.spool) * min(1.0, DT / self.tau_spool)
            mil = self.milthrust * self.t_mil(P)
            idle = self.milthrust * self.t_idle(P)
            aug = self.maxthrust * self.t_aug(P)
            s1 = self.spool.clamp(0, 1)
            return torch.where(self.spool <= 1.0, idle + (mil - idle) * s1 * s1, mil + (aug - mil) * (self.spool - 1.0))
        # FGTurbine::Calculate + Run (phase tpRun). fcs/throttle-pos-norm = 2 x cmd (f16.xml Throttle channel; the
        # command is clipped to [0, 1] as dogfight Command.clipped does); above 1 it is the afterburner command
        pos = (2.0 * cmd[:, 3]).clamp(0, 2)
        augc = (pos - 1.0).clamp_min(0.0)
        pos = pos.clamp(max=1.0)
        # N2 = Seek(N2, idle + pos x (max - idle), up, down): FGSpoolUp uses the previous frame's N2norm and the
        # density ratio of this frame
        nn = ((self.n2 - self.idlen2) / self.n2f + 0.1).clamp(max=1.0)
        den = 1.0 + 3.0 * (1.0 - nn) ** 3 + (1.0 - P["atmosphere/rho"] / RHO_SL)
        d = self.idlen2 + pos * self.n2f - self.n2
        n2 = self.n2 + torch.minimum(torch.maximum(d, -self.n2_down * DT / den), self.n2_up * DT / den)
        x = (n2 - self.idlen2) / self.n2f                                    # N2norm
        idle = self.milthrust * self.t_idle(P)
        thrust = idle + (self.milthrust - idle) * self.t_mil(P) * x * x
        if self.bleed:                                     # bleed while the afterburner was off last frame
            thrust = torch.where(self.aug_on, thrust, thrust * (1.0 - self.bleed))
        aug_on = augc > 0                                  # augmethod 2: afterburner thrust immediate
        thrust = torch.where(aug_on, thrust + (self.maxthrust * self.t_aug(P) - thrust) * augc, thrust)
        if off is not None:
            n2 = torch.where(off, self.n2, n2)
            thrust = torch.where(off, torch.zeros_like(thrust), thrust)
            aug_on = aug_on & ~off
        self.n2, self.aug_on = n2, aug_on
        self.spool = (n2 - self.idlen2) / self.n2f + torch.where(aug_on, augc, torch.zeros_like(augc))   # diagnostic
        return thrust

    def _propagate(self):
        """JSBSim FGPropagate with the stored derivatives; rows without derivatives (first step after a reset) stay."""
        go = self.n_deriv > 0
        first = (self.n_deriv == 1)[:, None]                # integrator histories start (JSBSim InitializeDerivatives)
        g1 = go[:, None]
        p, q, r = self.pqr.unbind(1)
        w_, x_, y_, z_ = self.q.unbind(1)
        qd = 0.5 * torch.stack([-x_ * p - y_ * q - z_ * r, w_ * p + y_ * r - z_ * q,
                                w_ * q - x_ * r + z_ * p, w_ * r + x_ * q - y_ * p], 1)
        q_new = self.q + qd * DT                             # rect. Euler with the OLD rates
        q_new = q_new / q_new.norm(dim=1, keepdim=True)
        pqr_new = self.pqr + self.pqr_dot * DT               # rect. Euler
        vn = torch.einsum("nij,nj->ni", self.dcm_bn(), self.uvw)        # inertial velocity before the update
        vn1 = torch.where(first, vn, self.vn1)
        vn2 = torch.where(first, vn, self.vn2)
        pos_new = self.pos + (23.0 * vn - 16.0 * vn1 + 5.0 * vn2) / 12.0 * DT            # AB3 on the old velocity
        a1 = torch.where(first, self.vdot, self.vdot1)
        v_new = vn + (1.5 * self.vdot - 0.5 * a1) * DT                                   # AB2, inertial frame
        self.q = torch.where(g1, q_new, self.q)
        self.pqr = torch.where(g1, pqr_new, self.pqr)
        self.pos = torch.where(g1, pos_new, self.pos)
        self.uvw = torch.where(g1, torch.einsum("nji,nj->ni", self.dcm_bn(), v_new), self.uvw)  # new attitude
        self.vn2 = torch.where(g1, vn1, self.vn2)
        self.vn1 = torch.where(g1, vn, self.vn1)
        self.vdot1 = torch.where(g1, self.vdot, self.vdot1)

    def _step_legacy(self, cmd):
        """The pre-2026-10-07 order: FCS, forces, semi-implicit integration and aux in one frame (reacts a frame early)."""
        P = self.P
        self.cmd = cmd
        P["fcs/aileron-cmd-norm"], P["fcs/elevator-cmd-norm"] = cmd[:, 0], cmd[:, 1]
        P["fcs/rudder-cmd-norm"], P["fcs/throttle-cmd-norm"] = cmd[:, 2], cmd[:, 3]
        self.fcs.run(P, self.fcs_state)
        for name, f in self.globals:
            P[name] = f(P)
        F = {ax: sum(f(P) for f in fs) for ax, fs in self.axes.items()}
        al, be = P["aero/alpha-rad"], P["aero/beta-rad"]
        ca, sa, cb, sb = torch.cos(al), torch.sin(al), torch.cos(be), torch.sin(be)
        D, Sd, L = F["DRAG"], F["SIDE"], F["LIFT"]
        # wind -> body (F_wind = [-D, S, -L])
        fx = -D * ca * cb - Sd * ca * sb + L * sa
        fy = -D * sb + Sd * cb
        fz = -D * sa * cb - Sd * sa * sb - L * ca
        Fa = torch.stack([fx, fy, fz], 1)
        W_ = self.weight_lbs()
        cgx_, cgz_ = self._mass_props(W_)[4:]
        r_aero = torch.stack([-(AERORP_IN[0] - cgx_) / 12.0, torch.zeros_like(cgx_), -(AERORP_IN[2] - cgz_) / 12.0], 1)
        self._r_pilot = torch.stack([-(PILOT_IN[0] - cgx_) / 12.0, torch.zeros_like(cgx_), -(PILOT_IN[2] - cgz_) / 12.0], 1)
        Ma = torch.stack([F["ROLL"], F["PITCH"], F["YAW"]], 1) + torch.cross(r_aero, Fa, dim=1)
        thrust = self._engine(cmd)
        P["diag/drag-lbs"], P["diag/lift-lbs"], P["diag/thrust-lbs"] = D, L, thrust
        Ft = torch.stack([thrust, torch.zeros_like(thrust), torch.zeros_like(thrust)], 1)
        r_thrust = torch.stack([cgx_ / 12.0, torch.zeros_like(cgx_), cgz_ / 12.0], 1)   # thruster at the origin
        Mt = torch.cross(r_thrust, Ft, dim=1)
        Fb, Mb = Fa + Ft, Ma + Mt
        # mass properties
        W = self.weight_lbs()
        mass = W / G_FT
        ixx, iyy, izz, ixz, cgx, cgz = self._mass_props(W)
        p, q, r = self.pqr.unbind(1)
        # rigid-body rates (ixz coupling)
        Lm, Mm, Nm = Mb.unbind(1)
        gam = ixx * izz - ixz * ixz
        pdot = (izz * (Lm + ixz * p * q - (izz - iyy) * q * r) + ixz * (Nm - ixz * q * r - (iyy - ixx) * p * q)) / gam
        qdot = (Mm - (ixx - izz) * p * r - ixz * (p * p - r * r)) / iyy
        rdot = (ixz * (Lm + ixz * p * q - (izz - iyy) * q * r) + ixx * (Nm - ixz * q * r - (iyy - ixx) * p * q)) / gam
        omega_dot = torch.stack([pdot, qdot, rdot], 1)
        C = self.dcm_bn()
        if self.earth == "legacy":
            g_b = torch.einsum("nji,j->ni", C, self._g_ned)
        else:
            g_b = torch.einsum("nji,nj->ni", C, self.gravity_ned())
        acc_spec = Fb / mass[:, None]                                       # specific force, body
        uvw_dot = acc_spec + g_b - torch.cross(self.pqr, self.uvw, dim=1)
        # pilot-station load factor (what the host reports as G, sign flipped later)
        rp = self._r_pilot
        a_pilot = acc_spec + torch.cross(omega_dot, rp, dim=1) + torch.cross(self.pqr, torch.cross(self.pqr, rp, dim=1), dim=1)
        P["accelerations/n-pilot-z-norm"] = a_pilot[:, 2] / G_FT
        P["accelerations/n-pilot-y-norm"] = a_pilot[:, 1] / G_FT
        # integrate like JSBSim's F-16 defaults: rotational rate and attitude rectangular Euler, body velocity
        # Adams-Bashforth 2, position Adams-Bashforth 3 (Euler on uvw adds energy in every turn: +20-40 kt after
        # 20 s of hard manoeuvring in a replay of a JSBSim round)
        fresh = self.hist_fresh[:, None]
        ud1 = torch.where(fresh, uvw_dot, self.ud1)
        self.pqr = self.pqr + omega_dot * DT
        self.uvw = self.uvw + (1.5 * uvw_dot - 0.5 * ud1) * DT
        self.ud1 = uvw_dot
        p, q, r = self.pqr.unbind(1)
        w_, x_, y_, z_ = self.q.unbind(1)
        qdot_q = 0.5 * torch.stack([-x_ * p - y_ * q - z_ * r, w_ * p + y_ * r - z_ * q,
                                    w_ * q - x_ * r + z_ * p, w_ * r + x_ * q - y_ * p], 1)
        self.q = self.q + qdot_q * DT
        self.q = self.q / self.q.norm(dim=1, keepdim=True)
        vn = torch.einsum("nij,nj->ni", self.dcm_bn(), self.uvw)
        vn1 = torch.where(fresh, vn, self.vn1)
        vn2 = torch.where(fresh, vn, self.vn2)
        self.pos = self.pos + (23.0 * vn - 16.0 * vn1 + 5.0 * vn2) / 12.0 * DT
        self.vn2, self.vn1 = vn1, vn
        self.hist_fresh = torch.zeros_like(self.hist_fresh)
        self.time = self.time + DT
        self.thrust = thrust
        self._aux()

    # ---- outputs in the host's packet terms
    def v_ned(self):
        return torch.einsum("nij,nj->ni", self.dcm_bn(), self.uvw)

    def nz(self):
        return -self.P["accelerations/n-pilot-z-norm"]
