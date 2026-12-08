"""Batched Aegis-scored duels on the GPU (our own code). N pairs = 2N aircraft in one F16Batch.

Per frame: official scoring (body-axis TA/AA, distance factor, 1 deg cone at 500-3000 ft, 3 s cumulative kill,
crash < 50 m, collision < 15 m, over-9G, 300 s timeout) and, for each side, the same estimator the CPU agent uses at
match time (his acceleration from velocity differences, his nose from the alpha model, both players' estimated attack
frames and position sums). Every 6 frames: a 50-d observation per side with exactly the CPU rl/obs.py layout, so
policies move between the CPU env, this env and the match player unchanged.
Scoring (= dogfight/score/rules.py ScoreConfig defaults, the official tournament chart):
  S_adv  = 10000 x cone seconds - 100 x over-9G seconds + 1 x sum of P_t over frames (reading='second': sum / 60)
  S_kill = 30000 x (1 + (300 - t_kill) / 300) for the side whose cone time reaches 3 s (t_kill = kill frame / 60)
  Tallies freeze on the frame the round ends, as on the CPU scorer.
Round end: one killer -> he wins; one crash (< 50 m or a departed GPU airframe) -> he loses, the other wins;
  timeout and double kill -> by total score (S_adv + S_kill). rules='official' (default): collision and double crash
  decided on score as rules.py does; rules='house': a collision and a double crash are a loss for both sides.
Reward for each side: (dS_adv_me - dS_adv_him) / s_scale per decision; at the end + (S_kill_me - S_kill_him) / s_scale
  + win / - loss (0 for a draw).
Observation (layout = rl/obs.py: base 50 [+ ground 3] [+ extra 32] + 4 x n_hist, in that order):
  est='legacy' (fast path without the extra block): a GPU estimator close to the CPU one (his weight and density from
    the GPU aircraft, |nz| > 9 truth tally, frame clock from 0, a simplified first observation after a reset).
  est='cpu' (forced by extra=True, the 105-input layout 50 + 3 + 32 + 20): each side's observation is built
    exactly as rl/obs.py ObsBuilder + dogfight.tactics.estimate.EnemyEstimator build it from the host packet, batched:
    the packet is _packet() (flat-world version of dogfight.io.packets.Obs); per frame _cpu_update() = ObsBuilder.update
    (his acceleration EMA, alpha-model nose with ISA density at his altitude and the dogfight.tactics.model weight
    model, both players' attack frames / P_t sums from the frame the position starts to change, nz > 9 count, frame
    count incl. the reset packet, own-acceleration EMA); _obs_cpu() = ObsBuilder.build incl. extra_features().
    Verified by injecting the states of real CPU JSBSim rounds frame by frame: every feature within 1e-3 of the CPU
    ObsBuilder after the 2 s warm-up.
"""
import math

import numpy as np
import torch

from .fdm import F16Batch

FT = 0.3048
G0 = 9.80665
K_ALPHA, K_ALPHA_W = 1410.6, 22600.0
ESTS = ("legacy", "cpu")
_D = math.pi / 180.0
DEC = 6
KILL_FRAMES = 180                       # 3 s cumulative in the cone
MAX_FRAMES = 18000                      # 300 s
# (W_time per cone second, W_G per over-9G second, W_pos per P_t unit, W_base of S_kill)
W1002 = (10000.0, 100.0, 1.0, 30000.0)  # binding (organizer chart 2026-10-02)
W0918 = (2000.0, 1000.0, 10.0, 0.0)     # what this env scored with until 2026-10-07 (no kill bonus)


def _dist_factor(r):
    return torch.where(r < 150, 0.1, torch.where(r < 500, 1.2, torch.where(r < 1500, 1.0, torch.where(r < 3000, 0.5, 0.1))))


def _norm(a):
    return ((math.pi / 2 - a) / (math.pi / 2)).clamp_min(0.0)


def _ang(a, b):
    """Angle between a and b (0 for a zero vector, as the CPU angle_between). atan2(|a x b|, a.b) instead of acos of the
    normalised dot (until 2026-10-07): float32 acos near the 1 deg cone edge is off by ~2e-4 deg, which moved a kill one
    frame against the float64 CPU scorer; atan2 keeps TA / AA within ~1e-6 deg of it."""
    return torch.atan2(torch.cross(a, b, dim=-1).norm(dim=-1), (a * b).sum(-1))


def _slog(x, k=100.0):
    return torch.sign(x) * torch.log1p(x.abs() / k)


def _dot(a, b):
    return (a * b).sum(-1)


def _unit(v):
    """rl/obs.py _unit: v / |v|, the zero vector when |v| <= 1e-9."""
    n = v.norm(dim=-1, keepdim=True)
    return torch.where(n > 1e-9, v / n.clamp_min(1e-30), torch.zeros_like(v))


def _vframe(x_axis):
    """rl/obs.py _frame: x along x_axis, y horizontal (unit(down x x)), z = x cross y; NED rows."""
    x = _unit(x_axis)
    y = _unit(torch.stack([-x[:, 1], x[:, 0], torch.zeros_like(x[:, 0])], 1))     # (0, 0, 1) x x
    return x, y, torch.cross(x, y, dim=1)


def _az_el(v, fx, fy, fz):
    a, b, c = _dot(v, fx), _dot(v, fy), _dot(v, fz)
    return torch.atan2(b, a), torch.atan2(-c, torch.hypot(a, b))


def _tb(C, v):
    """C^T v per row (NED -> body)."""
    return torch.einsum("nji,nj->ni", C, v)


class GpuDuel:
    def __init__(self, n_pairs, device="cuda", reading="frame", s_scale=10000.0, win=10.0, loss=-10.0, seed=0, n_hist=0,
                 ground=False, rules="official", weights=W1002, fdm_order=None, fdm_engine=None,
                 fdm_kinematic=None, extra=False, est=None, fdm_earth=None, openings=None):
        """openings (optional, 2026-10-07): dict of (n_pairs,) arrays alt_ft, range_ft, psi2_rad (side 1 = P2 heading),
        side (+-1) - every reset of pair i uses opening i (dogfight.sim.match.place geometry: P1 = side 0 on P2's beam,
        opposite heading, both 340 KCAS) instead of a random draw. None (default) = the random openings, unchanged."""
        if rules not in ("house", "official"):
            raise ValueError(f"GpuDuel rules={rules!r}: 'house' (collision / double crash = loss for both) or 'official'")
        if reading not in ("frame", "second"):
            raise ValueError(f"GpuDuel reading={reading!r}: 'frame' or 'second'")
        self.extra = bool(extra)                # rl/obs.py extra block (32 features) between ground and history
        self.est = ("cpu" if self.extra else "legacy") if est is None else est
        if self.est not in ESTS:
            raise ValueError(f"GpuDuel est={self.est!r}: one of {ESTS}")
        if self.extra and self.est != "cpu":
            raise ValueError("GpuDuel extra=True (105-input layout) is defined on the CPU estimator: est='cpu' (or None)")
        if self.est == "cpu":
            self._cpu_constants()
        self.rules = rules
        self.w_time, self.w_g, self.w_pos, self.w_base = (float(w) for w in weights)
        self.n, self.dev = n_pairs, torch.device(device)
        self.openings = None if openings is None else {
            k: torch.as_tensor(np.asarray(openings[k], dtype=np.float32), device=self.dev)
            for k in ("alt_ft", "range_ft", "psi2_rad", "side")}
        if self.openings is not None:
            assert all(v.shape == (n_pairs,) for v in self.openings.values()), "openings: one value per pair"
        self.n_hist = n_hist
        self.ground = ground                    # rl/obs.py ground block (3 features) between the base and the history
        if ground:
            from dogfight.tactics.recovery_table import GAM_GRID, MU_GRID, V_GRID, table
            t = lambda a: torch.tensor(np.asarray(a), device=self.dev, dtype=torch.float32)
            self._rt, self._rv, self._rg, self._rm = t(table()), t(V_GRID), t(GAM_GRID), t(MU_GRID)
        self.hist = torch.zeros(2 * n_pairs, n_hist, 4, device=self.dev)       # own commands, newest first (raw)
        self.packet_hook = None                 # est='cpu': f(packet dict) -> packet dict (test tools substitute fields)
        self.reading, self.s_scale, self.win, self.loss = reading, s_scale, win, loss
        # None = gpusim.fdm.ORDER / ENGINE / KINEMATIC / EARTH (all 'jsbsim' since 10-07)
        self.ac = F16Batch(2 * n_pairs, device, order=fdm_order, engine=fdm_engine, kinematic=fdm_kinematic,
                           earth=fdm_earth)
        self.g = torch.Generator(device=self.dev).manual_seed(seed)
        z = torch.zeros(2 * n_pairs, device=self.dev)
        self.ac.reset(z + 15000.0, z, z + 700.0)
        self._alloc()
        self.reset_where(torch.ones(n_pairs, dtype=torch.bool, device=self.dev))

    def _alloc(self):
        n2 = 2 * self.n
        z = lambda *s: torch.zeros(*s, device=self.dev)
        self.frame = z(self.n)
        self.att, self.pos_sum, self.overg = z(n2), z(n2), z(n2)             # truth tallies per aircraft
        self.kill_frame = z(n2) - 1.0                                          # frame his cone time reached 3 s, -1 none
        self.est_att_me, self.est_att_him = z(n2), z(n2)                       # each side's own estimates
        self.est_pos_me, self.est_pos_him = z(n2), z(n2)
        self.v_prev, self.acc = z(n2, 3), z(n2, 3)
        self.adv_prev = z(n2)
        if self.est == "cpu":                   # ObsBuilder + EnemyEstimator state per aircraft (rl/obs.py)
            self.c_acc, self.c_vprev = z(n2, 3), z(n2, 3)                     # his acceleration EMA, his last v_ned
            self.c_aown, self.c_voprev = z(n2, 3), z(n2, 3)                   # own acceleration EMA, own last v_ned
            self.c_fobs, self.c_fest, self.c_overg = z(n2), z(n2), z(n2)      # ObsBuilder.frames, estimator frames, nz>9
            self.c_att_me, self.c_att_him = z(n2), z(n2)                      # AdvantageTracker attack frames
            self.c_pos_me = torch.zeros(n2, device=self.dev, dtype=torch.float64)   # P_t sums (float64 as the CPU)
            self.c_pos_him = torch.zeros(n2, device=self.dev, dtype=torch.float64)

    def _cpu_constants(self):
        """Constants of the CPU observation, read from the CPU modules themselves."""
        from dogfight.score.rules import ScoreConfig
        from dogfight.tactics import estimate as E
        from dogfight.tactics import model as M
        from rl.obs import obs_size
        cfg, e0 = ScoreConfig(), E.EnemyEstimator()
        self._k_his = min(1.0, E.DT / e0.tau)                         # his acceleration EMA gain
        self._k_own = min(1.0, (1.0 / 60.0) / 0.1)                    # ObsBuilder own-acceleration EMA gain
        self._cone_me = math.radians(cfg.cone_half_deg)
        self._cone_him = math.radians(cfg.cone_half_deg) + e0.margin   # his estimated nose: cone + threat margin
        self._rmin, self._rmax = float(cfg.min_range_m), float(cfg.max_range_m)
        self._k_alpha, self._k_alpha_w, self._w0_alpha = E.K_ALPHA, E.K_ALPHA_W_LBS, E.W0_FOR_ALPHA
        self._wmodel = (bool(M.FUEL_LOCK), M.W0_LBS, M.W_MAX_LBS, M.W_RATE_LBS_S)
        self._rho0 = M.RHO0
        self._obs_size = obs_size

    # ---- initial conditions (tournament openings: abeam, opposite headings, 3/6/9 kft, 10-20 kft, 340 KCAS)
    def _tas_from_cas(self, kcas, alt_ft):
        # the physics' own atmosphere (earth='jsbsim': geopotential, = JSBSim's ic/vc-kts conversion)
        T, P, rho, a = F16Batch.atmos(alt_ft, getattr(getattr(self, "ac", None), "earth", "legacy") == "jsbsim")
        vc = kcas / 0.592484
        qc = 2116.22 * ((1 + 0.2 * (vc / 1116.45) ** 2) ** 3.5 - 1.0)
        mach = torch.sqrt(5.0 * ((qc / P + 1.0) ** (2.0 / 7.0) - 1.0))
        return mach * a

    def reset_where(self, m):
        n = self.n
        if not bool(m.any()):
            return
        if self.openings is None:
            r = lambda: torch.rand(n, device=self.dev, generator=self.g)
            alt = 10000.0 + 10000.0 * r()
            rng = torch.tensor([3000.0, 6000.0, 9000.0], device=self.dev)[(r() * 3).long().clamp(max=2)]
            psi2 = 2 * math.pi * r()
            side = torch.where(r() < 0.5, -1.0, 1.0)
        else:                                   # injected openings (replays of CPU rounds)
            o = self.openings
            alt, rng, psi2, side = o["alt_ft"], o["range_ft"], o["psi2_rad"], o["side"]
        brg = psi2 + side * math.pi / 2
        vt = self._tas_from_cas(torch.full((n,), 340.0, device=self.dev), alt)
        z = torch.zeros(n, device=self.dev)
        alt2, psi, vt2 = torch.cat([alt, alt]), torch.cat([psi2 + math.pi, psi2]), torch.cat([vt, vt])
        north = torch.cat([rng * torch.cos(brg), z])
        east = torch.cat([rng * torch.sin(brg), z])
        mm = torch.cat([m, m])
        self.ac.reset_where(mm, alt2, psi, vt2, north, east)
        for name in ("att", "pos_sum", "overg", "est_att_me", "est_att_him", "est_pos_me", "est_pos_him", "adv_prev"):
            t = getattr(self, name)
            setattr(self, name, torch.where(mm, torch.zeros_like(t), t))
        self.kill_frame = torch.where(mm, torch.full_like(self.kill_frame, -1.0), self.kill_frame)
        self.frame = torch.where(m, torch.zeros_like(self.frame), self.frame)
        self.hist = torch.where(mm[:, None, None], torch.zeros_like(self.hist), self.hist)
        vned = self.ac.v_ned() * FT
        other = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(self.dev)
        # v_prev holds HIS previous velocity (bug until 10-05: own velocity -> a ~24000 m/s^2 spike in his estimated
        # acceleration / G for the first 1-2 s of every round, unlike the CPU EnemyEstimator)
        self.v_prev = torch.where(mm[:, None], vned[other], self.v_prev)
        self.acc = torch.where(mm[:, None], torch.zeros_like(self.acc), self.acc)
        if self.est == "cpu":
            self._cpu_reset(mm)

    # ---- CPU-exact observation (est='cpu'): rl/obs.py ObsBuilder + dogfight.tactics.estimate.EnemyEstimator, batched
    def _packet(self, pos=None, C=None, vned=None):
        """The host packet of every aircraft (2N rows) in SI, as dogfight.io.packets.Obs carries it, in the flat GPU
        world: rel = his position - mine (the CPU: geo.relative_ned), alt / tgt_alt = -down, v_o / v_t = NED velocities;
        plus C (body -> NED) and the Euler angles from the quaternion."""
        n, ac = self.n, self.ac
        other = torch.arange(2 * n, device=self.dev).roll(n)
        pos = ac.pos * FT if pos is None else pos
        C = ac.dcm_bn() if C is None else C
        v = ac.v_ned() * FT if vned is None else vned
        phi, th, psi = ac.euler()
        w = ac.uvw
        vt_ft = w.norm(dim=1)
        pk = dict(rel=pos[other] - pos, alt=-pos[:, 2], tgt_alt=-pos[other, 2], C=C, phi=phi, th=th, psi=psi,
                  v_o=v, v_t=v[other], pqr=ac.pqr, vc=ac.P["velocities/vc-fps"] * FT, vt=vt_ft * FT, nz=ac.nz(),
                  alpha=torch.atan2(w[:, 2], w[:, 0]), beta=torch.asin((w[:, 1] / vt_ft.clamp_min(1.0)).clamp(-1, 1)))
        return pk if self.packet_hook is None else self.packet_hook(pk)

    def _cpu_reset(self, mm, pk=None):
        """Rows mm start a round: ObsBuilder.reset() + update(reset packet) - his velocity and ours remembered, both
        EMAs 0, tallies 0, ObsBuilder.frames 1 (the reset packet counts), estimator frames 0 (no position change yet)."""
        pk = self._packet() if pk is None else pk
        m1 = mm[:, None]
        z3 = torch.zeros_like(self.c_acc)
        self.c_acc = torch.where(m1, z3, self.c_acc)
        self.c_aown = torch.where(m1, z3, self.c_aown)
        self.c_vprev = torch.where(m1, pk["v_t"], self.c_vprev)
        self.c_voprev = torch.where(m1, pk["v_o"], self.c_voprev)
        self.c_fobs = torch.where(mm, torch.ones_like(self.c_fobs), self.c_fobs)
        self.c_overg = torch.where(mm, (pk["nz"] > 9.0).to(self.c_overg.dtype), self.c_overg)
        for name in ("c_fest", "c_att_me", "c_att_him", "c_pos_me", "c_pos_him"):
            t = getattr(self, name)
            setattr(self, name, torch.where(mm, torch.zeros_like(t), t))

    def _cpu_weight(self, t_s):
        """dogfight.tactics.model.weight_lbs(t) (= W0_FOR_ALPHA / light_ratio(t) in the estimator)."""
        lock, w0, wmax, rate = self._wmodel
        if lock:
            return torch.full_like(t_s, wmax)
        return (w0 + rate * t_s.clamp_min(0.0)).clamp(max=wmax)

    def _cpu_estimate(self, pk):
        """EnemyEstimator._enemy (with the current acceleration EMA) + the Engagement of update(); no state change."""
        v = pk["v_t"]
        sp = v.norm(dim=1)
        vh = v / sp.clamp_min(1e-6)[:, None]
        f = self.c_acc - torch.tensor([0.0, 0.0, G0], device=self.dev)
        f_perp = f - _dot(f, vh)[:, None] * vh
        n_his = f.norm(dim=1) / G0
        lp = f_perp.norm(dim=1)
        lift = torch.where(lp[:, None] > 1e-3, f_perp / lp.clamp_min(1e-3)[:, None], torch.zeros_like(f_perp))
        w0 = self._wmodel[1]
        w_scale = (self._w0_alpha / (w0 / self._cpu_weight(self.c_fest / 60.0))) / self._k_alpha_w
        h = pk["tgt_alt"].clamp(0.0, 11000.0)
        rho = self._rho0 * ((288.15 - 0.0065 * h) / 288.15) ** 4.2559                 # model.isa_density(tgt_alt)
        alpha = (self._k_alpha * w_scale * lp / G0 / (rho * sp * sp).clamp_min(1.0)).clamp(max=math.radians(30.0))
        nose = torch.cos(alpha)[:, None] * vh + torch.sin(alpha)[:, None] * lift
        nose = nose / nose.norm(dim=1, keepdim=True).clamp_min(1e-9)
        rel = pk["rel"]
        r = rel.norm(dim=1)
        own = pk["C"][:, :, 0]
        ta_o, aa_o, ta_e, aa_e = _ang(own, rel), _ang(nose, rel), _ang(nose, -rel), _ang(own, -rel)
        df = _dist_factor(r)
        in_win = (r >= self._rmin) & (r <= self._rmax)
        return dict(accel=self.c_acc, n=n_his, lift=lift, nose=nose, ta_o=ta_o, aa_o=aa_o, ta_e=ta_e, aa_e=aa_e,
                    p_own=(_norm(ta_o) + _norm(aa_o)) * df, p_him=(_norm(ta_e) + _norm(aa_e)) * df,
                    att_own=in_win & (ta_o <= self._cone_me), att_him=in_win & (ta_e <= self._cone_him))

    def _cpu_update(self, pk):
        """One 60 Hz ObsBuilder.update(packet) for every aircraft (EnemyEstimator.update, nz > 9 count, frame count,
        own-acceleration EMA); keeps the packet and the estimate for _obs_cpu."""
        self.c_acc = self.c_acc + ((pk["v_t"] - self.c_vprev) * 60.0 - self.c_acc) * self._k_his
        self.c_vprev = pk["v_t"]
        e = self._cpu_estimate(pk)                  # uses the estimator frame count BEFORE this frame (as the CPU)
        self.c_fest = self.c_fest + 1.0             # started: every frame after the reset packet moves the aircraft
        self.c_att_me = self.c_att_me + e["att_own"]
        self.c_att_him = self.c_att_him + e["att_him"]
        self.c_pos_me = self.c_pos_me + e["p_own"].double()
        self.c_pos_him = self.c_pos_him + e["p_him"].double()
        self.c_overg = self.c_overg + (pk["nz"] > 9.0)
        self.c_fobs = self.c_fobs + 1.0
        self.c_aown = self.c_aown + ((pk["v_o"] - self.c_voprev) * 60.0 - self.c_aown) * self._k_own
        self.c_voprev = pk["v_o"]
        self._pk, self._est = pk, e

    def _cpu_cache(self, pos, vned, nz, los, r, other, e):
        """_cache filled from the CPU estimator (same keys as the GPU estimator path)."""
        return dict(pos=pos, vned=vned, nz=nz, los=los, r=r, other=other, en_nose=e["nose"], lift=e["lift"],
                    e_ta_o=e["ta_o"], e_aa_o=e["aa_o"], e_ta_e=e["ta_e"], e_aa_e=e["aa_e"], n_his=e["n"])

    def _obs_cpu(self):
        """rl/obs.py ObsBuilder.build for every aircraft: base 50 [+ ground 3] [+ extra 32] [+ history]."""
        pk, e = self._pk, self._est
        C, rel = pk["C"], pk["rel"]
        r = rel.norm(dim=1)
        u = rel / r.clamp_min(1e-6)[:, None]
        u_b = _tb(C, u)
        v_o, v_t = pk["v_o"], pk["v_t"]
        closure = -_dot(v_t - v_o, u)
        tleft = (300.0 - self.c_fobs / 60.0).clamp_min(0.0)
        ta, aa, tae, aae = e["ta_o"], e["aa_o"], e["ta_e"], e["aa_e"]
        acc, pqr = e["accel"], pk["pqr"]
        lead = torch.tanh((self.c_pos_me - self.c_pos_him) / 3000.0).to(r.dtype)
        cols = [torch.sin(pk["phi"]), torch.cos(pk["phi"]), torch.sin(pk["th"]), torch.cos(pk["th"]),
                torch.sin(pk["psi"]), torch.cos(pk["psi"]),
                pk["vt"] / 300.0, pk["vc"] / 250.0, pk["alt"] / 5000.0, v_o[:, 0] / 300.0, v_o[:, 1] / 300.0,
                v_o[:, 2] / 300.0, pqr[:, 0] / 2.0, pqr[:, 1] / 2.0, pqr[:, 2] / 2.0,
                pk["nz"] / 9.0, pk["alpha"] / 0.5, pk["beta"] / 0.2,
                _slog(rel[:, 0]), _slog(rel[:, 1]), _slog(rel[:, 2]), r / 3000.0, r.clamp(max=1000.0) / 1000.0,
                closure / 300.0,
                torch.sin(ta), torch.cos(ta), u_b[:, 0], u_b[:, 1], u_b[:, 2],
                torch.exp(-(ta * (180.0 / math.pi) / 3.0) ** 2),
                torch.sin(aa), torch.cos(aa), torch.sin(tae), torch.cos(tae), torch.sin(aae), torch.cos(aae),
                v_t[:, 0] / 300.0, v_t[:, 1] / 300.0, v_t[:, 2] / 300.0, v_t.norm(dim=1) / 300.0,
                acc[:, 0] / 90.0, acc[:, 1] / 90.0, acc[:, 2] / 90.0, e["n"] / 9.0,
                (pk["tgt_alt"] - pk["alt"]) / 2000.0,
                self.c_att_me / 180.0, self.c_att_him / 180.0, tleft / 300.0, lead, self.c_overg / 600.0]
        parts = [torch.stack(cols, 1)]
        if self.ground:
            parts.append(self._ground_core(pk["alt"], v_o, C, pk["vt"]))
        if self.extra:
            parts.append(self._extra(pk, e))
        if self.n_hist:
            parts.append(self.hist.reshape(r.shape[0], -1))
        x = torch.nan_to_num(torch.cat(parts, 1), nan=0.0, posinf=10.0, neginf=-10.0)
        assert x.shape[1] == self._obs_size(self.n_hist, self.ground, self.extra)
        return x

    def _extra(self, pk, e):
        """rl/obs.py extra_features (32): fine aim, relative motion in body / LOS frames, flight-path frames, his
        turn and pull, own acceleration and energy. Angles by atan2 (float32 acos near 0 deg is off by ~0.02 deg)."""
        C, rel = pk["C"], pk["rel"]
        r = rel.norm(dim=1).clamp_min(1.0)
        u = rel / r[:, None]
        ub = _tb(C, u)
        vo, vt = pk["v_o"], pk["v_t"]
        vrel = vt - vo
        pqr = pk["pqr"]
        ta = torch.atan2(torch.hypot(ub[:, 1], ub[:, 2]), ub[:, 0])
        A = [torch.tanh(torch.atan2(ub[:, 1], ub[:, 0]) / (3 * _D)),
             torch.tanh(torch.atan2(-ub[:, 2], torch.hypot(ub[:, 0], ub[:, 1])) / (3 * _D)),
             torch.tanh((1 * _D - ta) / (1 * _D)), torch.tanh((r - 152.4) / 300.0), torch.tanh((914.4 - r) / 300.0)]
        lx, ly, lz = _vframe(u)
        w_b = _tb(C, torch.cross(u, vrel, dim=1) / r[:, None])
        vtb, vrb = _tb(C, vt) / 300.0, _tb(C, vrel) / 300.0
        B = [vtb[:, 0], vtb[:, 1], vtb[:, 2], vrb[:, 0], vrb[:, 1], vrb[:, 2],
             _dot(vrel, ly) / 300.0, _dot(vrel, lz) / 300.0,
             torch.tanh(w_b[:, 1] / 0.3), torch.tanh(w_b[:, 2] / 0.3),
             torch.tanh((w_b[:, 1] - pqr[:, 1]) / 0.1), torch.tanh((w_b[:, 2] - pqr[:, 2]) / 0.1)]
        los_az, los_el = _az_el(u, *_vframe(vo))
        me_az, me_el = _az_el(-u, *_vframe(vt))
        Cb = [C[:, 2, 1], C[:, 2, 2],                                   # sin(phi) cos(theta), cos(phi) cos(theta)
              torch.tanh(los_az / (10 * _D)), torch.tanh(los_el / (10 * _D)),
              torch.tanh(me_az / (10 * _D)), torch.tanh(me_el / (10 * _D))]
        at = e["accel"]
        wt = torch.cross(vt, at, dim=1) / _dot(vt, vt).clamp_min(1.0)[:, None]
        vth = _unit(vt)
        d_raw = -u - _dot(-u, vth)[:, None] * vth
        d_us = _unit(d_raw)
        lift = e["lift"]
        k = torch.tanh(e["n"] / 3.0)
        ok = (lift.norm(dim=1) > 1e-6) & (d_us.norm(dim=1) > 1e-6)
        ang = torch.atan2(_dot(torch.cross(vth, lift, dim=1), d_us), _dot(lift, d_us))
        z = torch.zeros_like(k)
        Dd = [torch.tanh(_dot(wt, lx) / 0.3), torch.tanh(_dot(wt, ly) / 0.3), torch.tanh(_dot(wt, lz) / 0.3),
              torch.where(ok, k * torch.cos(ang), z), torch.where(ok, k * torch.sin(ang), z)]
        e_o = pk["alt"] + _dot(vo, vo) / (2 * 9.81)
        e_t = pk["tgt_alt"] + _dot(vt, vt) / (2 * 9.81)
        xe = (e_t - e_o) / 1000.0
        ab = _tb(C, self.c_aown) / 90.0
        E = [ab[:, 0], ab[:, 1], ab[:, 2], xe / (1.0 + xe.abs())]
        out = torch.stack(A + B + Cb + Dd + E, 1)
        assert out.shape[1] == 32
        return out

    # ---- one frame of physics + scoring + estimators
    def _frame(self, cmd, live=None):
        """live (n bool): pairs whose round is still running; a finished pair keeps flying until the reset at the end of
        the decision, but its truth tallies and clock stay frozen at the frame the round ended (CPU Scorer)."""
        self.ac.step(cmd)
        return self._observe(live)

    def _observe(self, live=None):
        """Everything of a frame after the physics step: scoring, estimators, terminations."""
        n = self.n
        if live is None:
            live = torch.ones(n, dtype=torch.bool, device=self.dev)
        live2 = torch.cat([live, live])
        self.frame = self.frame + live
        pos = self.ac.pos * FT                                   # NED m
        C = self.ac.dcm_bn()
        nose = C[:, :, 0]
        vned = self.ac.v_ned() * FT
        nz = self.ac.nz()
        other = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(self.dev)
        los = pos[other] - pos                                   # me -> him, per aircraft
        r = los.norm(dim=1)
        ta = _ang(nose, los)
        aa = _ang(nose[other], los)
        df = _dist_factor(r)
        p_t = (_norm(ta) + _norm(aa)) * df
        in_win = (r >= 152.4) & (r <= 914.4)
        attacking = in_win & (ta <= math.radians(1.0))
        self.att = self.att + (attacking & live2)
        self.pos_sum = self.pos_sum + torch.where(live2, p_t, torch.zeros_like(p_t))
        self.overg = self.overg + ((nz.abs() > 9.0) & live2)     # organizer 09/22: |G| > 9, both signs
        newly = live2 & (self.att >= KILL_FRAMES) & (self.kill_frame < 0)
        self.kill_frame = torch.where(newly, torch.cat([self.frame, self.frame]), self.kill_frame)
        if self.est == "cpu":
            self._cpu_update(self._packet(pos, C, vned))
            self._cache = self._cpu_cache(pos, vned, nz, los, r, other, self._est)
        else:
            self._legacy_estimator(pos, C, nose, vned, nz, other, los, r, ta, df, in_win, attacking)
        return self._terminations(pos, r)

    def _legacy_estimator(self, pos, C, nose, vned, nz, other, los, r, ta, df, in_win, attacking):
        """est='legacy' (fast GPU estimator): what each pilot can know - his acceleration and nose from
        his velocity history, both players' estimated attack frames and position sums."""
        raw = (vned[other] - self.v_prev) * 60.0
        self.acc = self.acc + (raw - self.acc) * (1.0 / 6.0)
        self.v_prev = vned[other]
        v_t = vned[other]
        sp = v_t.norm(dim=1).clamp_min(1e-6)
        vh = v_t / sp[:, None]
        f = self.acc - torch.tensor([0.0, 0.0, G0], device=self.dev)
        f_perp = f - (f * vh).sum(1, keepdim=True) * vh
        lp = f_perp.norm(dim=1)
        lift = torch.where(lp[:, None] > 1e-3, f_perp / lp.clamp_min(1e-3)[:, None], torch.zeros_like(f_perp))
        rho = self.ac.P["atmosphere/rho"][other] * 515.379                  # slug/ft^3 -> kg/m^3
        w_scale = self.ac.weight_lbs()[other] / K_ALPHA_W
        alpha_e = (K_ALPHA * w_scale * lp / G0 / (rho * sp * sp).clamp_min(1.0)).clamp(max=math.radians(30.0))
        en_nose = torch.cos(alpha_e)[:, None] * vh + torch.sin(alpha_e)[:, None] * lift
        e_ta_o, e_aa_o = ta, _ang(en_nose, los)
        e_ta_e, e_aa_e = _ang(en_nose, -los), _ang(nose, -los)
        self.est_pos_me = self.est_pos_me + (_norm(e_ta_o) + _norm(e_aa_o)) * df
        self.est_pos_him = self.est_pos_him + (_norm(e_ta_e) + _norm(e_aa_e)) * df
        self.est_att_me = self.est_att_me + attacking
        self.est_att_him = self.est_att_him + (in_win & (e_ta_e <= math.radians(5.0)))
        self._cache = dict(pos=pos, vned=vned, nz=nz, los=los, r=r, en_nose=en_nose, e_ta_o=e_ta_o, e_aa_o=e_aa_o,
                           e_ta_e=e_ta_e, e_aa_e=e_aa_e, n_his=f.norm(dim=1) / G0, other=other, lift=lift)

    def _terminations(self, pos, r):
        """Per pair: crash (< 50 m or a departed airframe, sanitised here), kill, collision, timeout."""
        n = self.n
        alt = -pos[:, 2]
        crash = alt < 50.0
        # a departed GPU airframe (non-finite state, e.g. deep stall/spin outside the tables) counts as a crash and is
        # sanitised so the pair can finish and reset
        bad = ~(torch.isfinite(self.ac.pos).all(1) & torch.isfinite(self.ac.uvw).all(1) & torch.isfinite(self.ac.q).all(1)
                & torch.isfinite(self.ac.pqr).all(1))
        self.n_bad = getattr(self, "n_bad", 0) + int(bad.sum())          # diagnostics: departed GPU airframes
        self.n_low = getattr(self, "n_low", 0) + int(crash.sum())
        if bool(bad.any()):
            crash = crash | bad
            self.ac.pos = torch.nan_to_num(self.ac.pos)
            self.ac.uvw = torch.nan_to_num(self.ac.uvw)
            self.ac.pqr = torch.nan_to_num(self.ac.pqr)
            self.ac.q = torch.where(bad[:, None], torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.dev), self.ac.q)
            self.ac.sanitize(bad)                                # stored derivatives (JSBSim order) too
        kill = self.att >= KILL_FRAMES
        coll = r[:n] < 15.0
        tout = self.frame >= MAX_FRAMES
        return crash, kill, coll, tout

    def _adv(self):
        """S_adv per aircraft (2N) from the truth tallies (rules.py PlayerTally.s_adv)."""
        a = self.w_time * self.att / 60.0 - self.w_g * self.overg / 60.0
        pos = self.pos_sum if self.reading == "frame" else self.pos_sum / 60.0
        return a + self.w_pos * pos

    def _kill_bonus(self):
        """S_kill per aircraft (2N): W_base x (1 + (300 - t_kill) / 300) for a killer, else 0 (rules.py PlayerTally.s_kill)."""
        t = self.kill_frame / 60.0
        return torch.where(self.kill_frame >= 0, self.w_base * (1.0 + (300.0 - t) / 300.0), torch.zeros_like(t))

    def obs(self):
        if self.est == "cpu":
            return self._obs_cpu()
        c, P = self._cache, self.ac.P
        phi, th, psi = self.ac.euler()
        uvw = self.ac.uvw * FT
        vt = uvw.norm(dim=1)
        C = self.ac.dcm_bn()
        u = c["los"] / c["r"].clamp_min(1e-6)[:, None]
        u_b = torch.einsum("nji,nj->ni", C, u)
        v_t = c["vned"][c["other"]]
        closure = -((v_t - c["vned"]) * u).sum(1)
        tleft = (300.0 - self.frame / 60.0).clamp_min(0.0)
        tl2 = torch.cat([tleft, tleft])
        w = self.ac.uvw
        alpha = torch.atan2(w[:, 2], w[:, 0])
        beta = torch.asin((w[:, 1] / w.norm(dim=1).clamp_min(1.0)).clamp(-1, 1))
        cols = [torch.sin(phi), torch.cos(phi), torch.sin(th), torch.cos(th), torch.sin(psi), torch.cos(psi),
                vt / 300.0, P["velocities/vc-fps"] * FT / 250.0, -c["pos"][:, 2] / 5000.0,
                c["vned"][:, 0] / 300.0, c["vned"][:, 1] / 300.0, c["vned"][:, 2] / 300.0,
                self.ac.pqr[:, 0] / 2.0, self.ac.pqr[:, 1] / 2.0, self.ac.pqr[:, 2] / 2.0,
                c["nz"] / 9.0, alpha / 0.5, beta / 0.2,
                _slog(c["los"][:, 0]), _slog(c["los"][:, 1]), _slog(c["los"][:, 2]),
                c["r"] / 3000.0, c["r"].clamp(max=1000.0) / 1000.0, closure / 300.0,
                torch.sin(c["e_ta_o"]), torch.cos(c["e_ta_o"]), u_b[:, 0], u_b[:, 1], u_b[:, 2],
                torch.exp(-(c["e_ta_o"] * 57.29578 / 3.0) ** 2),
                torch.sin(c["e_aa_o"]), torch.cos(c["e_aa_o"]), torch.sin(c["e_ta_e"]), torch.cos(c["e_ta_e"]),
                torch.sin(c["e_aa_e"]), torch.cos(c["e_aa_e"]),
                v_t[:, 0] / 300.0, v_t[:, 1] / 300.0, v_t[:, 2] / 300.0, v_t.norm(dim=1) / 300.0,
                self.acc[:, 0] / 90.0, self.acc[:, 1] / 90.0, self.acc[:, 2] / 90.0, c["n_his"] / 9.0,
                (-c["pos"][c["other"], 2] + c["pos"][:, 2]) / 2000.0,
                self.est_att_me / 180.0, self.est_att_him / 180.0, tl2 / 300.0,
                torch.tanh((self.est_pos_me - self.est_pos_him) / 3000.0), self.overg / 600.0]
        x = torch.nan_to_num(torch.stack(cols, 1), nan=0.0, posinf=10.0, neginf=-10.0)
        if self.ground:
            x = torch.cat([x, self._ground(c, C, vt)], 1)
        return torch.cat([x, self.hist.reshape(x.shape[0], -1)], 1) if self.n_hist else x

    def _ground(self, c, C, vt):
        """rl/obs.py ground_features, batched: tanh(h / 500), time to impact / 30, tanh((h - recovery loss) / 300) with
        h above the 50 m crash line and the loss trilinear in dogfight.tactics.recovery_table (TAS, flight-path angle,
        |bank of the lift about the velocity| as dogfight.supervisor.protect.wind_bank)."""
        return self._ground_core(-c["pos"][:, 2], c["vned"], C, vt)

    def _ground_core(self, alt, v, C, vt):
        """alt (m above sea level), v (NED m/s), C (body -> NED), vt (TAS m/s)."""
        h = alt - 50.0
        climb = -v[:, 2]
        tti = torch.where(climb < -1.0, h / (-climb).clamp_min(1.0), torch.full_like(h, 30.0))
        sp = v.norm(dim=1).clamp_min(1e-6)
        vh = v / sp[:, None]
        gam = torch.asin((climb / vt.clamp_min(1.0)).clamp(-1.0, 1.0))
        up = torch.tensor([0.0, 0.0, -1.0], device=self.dev).expand_as(vh)
        up_p = up - (up * vh).sum(1, keepdim=True) * vh
        upn = up_p.norm(dim=1)
        up_p = up_p / upn.clamp_min(1e-3)[:, None]
        lift = -C[:, :, 2]
        lift = lift - (lift * vh).sum(1, keepdim=True) * vh
        right = torch.cross(vh, up_p, dim=1)
        mu = torch.where(upn < 1e-3, torch.zeros_like(h), torch.atan2((lift * right).sum(1), (lift * up_p).sum(1)))
        lost = self._loss(vt.clamp_min(50.0), gam, mu)
        return torch.stack([torch.tanh(h / 500.0), tti.clamp(0.0, 30.0) / 30.0, torch.tanh((h - lost) / 300.0)], 1)

    def _loss(self, V, gam, mu):
        T, VG, GG, MG = self._rt, self._rv, self._rg, self._rm
        v = V.clamp(float(VG[0]), float(VG[-1]))
        g = gam.clamp(float(GG[0]), float(GG[-1]))
        m = torch.remainder(mu + math.pi, 2 * math.pi) - math.pi
        m = m.abs().clamp(0.0, math.pi)

        def cell(grid, x):
            i = (torch.searchsorted(grid, x.contiguous()) - 1).clamp(0, len(grid) - 2)
            return i, (x - grid[i]) / (grid[i + 1] - grid[i])
        iv, fv = cell(VG, v)
        ig, fg = cell(GG, g)
        im, fm = cell(MG, m)
        out = torch.zeros_like(V)
        for dv, wv in ((0, 1 - fv), (1, fv)):
            for dg, wg in ((0, 1 - fg), (1, fg)):
                for dm, wm in ((0, 1 - fm), (1, fm)):
                    out = out + wv * wg * wm * T[iv + dv, ig + dg, im + dm]
        return out

    def step(self, cmd2n):
        """cmd2n: 2N x 4 held for 6 frames. Returns obs (2N x 50), reward (2N), done (N), info dict."""
        n = self.n
        done = torch.zeros(n, dtype=torch.bool, device=self.dev)
        how = torch.zeros(n, dtype=torch.long, device=self.dev)      # 1 kill 2 crash 3 collision 4 timeout
        crash_side = torch.zeros(2 * n, dtype=torch.bool, device=self.dev)
        kill_side = torch.zeros(2 * n, dtype=torch.bool, device=self.dev)
        self._push_hist(cmd2n)
        for _ in range(DEC):
            new = ~done
            crash, kill, coll, tout = self._frame(cmd2n, new)
            cp = crash[:n] | crash[n:]
            kp = kill[:n] | kill[n:]
            how = torch.where(new & coll, 3, torch.where(new & cp, 2, torch.where(new & kp, 1, torch.where(new & tout, 4, how))))   # organizer 10-14: collision > crash > kill > timeout
            crash_side = crash_side | (torch.cat([new, new]) & crash)
            kill_side = kill_side | (torch.cat([new, new]) & kill)
            done = done | kp | cp | coll | tout
            # a finished pair keeps flying until the reset below; _frame froze its tallies at the end frame
        adv = self._adv()
        other = self._cache["other"]
        lead = adv - adv[other]
        rew = (lead - self.adv_prev) / self.s_scale
        self.adv_prev = lead
        d2 = torch.cat([done, done])
        sk = self._kill_bonus()
        sk = torch.where(torch.cat([how, how]) == 1, sk, torch.zeros_like(sk))   # S_kill only when the round ends as a kill
        total = adv + sk
        t_lead = total - total[other]
        kill_me, kill_him = kill_side, kill_side[other]
        crash_me, crash_him = crash_side, crash_side[other]
        h2 = torch.cat([how, how])
        # how 1 kill, 2 crash, 3 collision, 4 timeout; same-frame priority collision > crash > kill (organizer 10-14)
        if self.rules == "house":
            by_score = (h2 == 4) | ((h2 == 1) & kill_me & kill_him)
            won = torch.where(by_score, t_lead > 0, ((h2 == 1) & kill_me & ~kill_him) | ((h2 == 2) & crash_him & ~crash_me))
            lost = torch.where(by_score, t_lead < 0, ((h2 == 1) & kill_him & ~kill_me) | ((h2 == 2) & crash_me) | (h2 == 3))
        else:
            by_score = (h2 == 3) | (h2 == 4) | ((h2 == 1) & kill_me & kill_him) | ((h2 == 2) & crash_me & crash_him)
            won = torch.where(by_score, t_lead > 0, ((h2 == 1) & kill_me & ~kill_him) | ((h2 == 2) & crash_him & ~crash_me))
            lost = torch.where(by_score, t_lead < 0, ((h2 == 1) & kill_him & ~kill_me) | ((h2 == 2) & crash_me & ~crash_him))
        won, lost = won & d2, lost & d2
        rew = rew + d2 * (sk - sk[other]) / self.s_scale
        rew = torch.nan_to_num(rew + won * self.win + lost * self.loss)
        info = {"done": done, "how": how, "won": won[:n], "lost": lost[:n],
                # per aircraft (2N, side 0 rows [0, N)), as of the end of this decision (before any reset):
                # the truth tallies the score is computed from, S_adv, S_kill, and the side's own won / lost
                "frame": self.frame, "att": self.att, "overg": self.overg, "pos_sum": self.pos_sum,
                "kill_frame": self.kill_frame, "s_adv": adv, "s_kill": sk, "won2": won, "lost2": lost}
        obs = self.obs()
        self.reset_where(done)
        if bool(done.any()):
            obs = torch.where(d2[:, None], self.obs_after_reset(d2), obs)
        return obs, rew, done, info

    def _push_hist(self, cmd2n):
        """The command just decided (ObsBuilder.push): raw levels, throttle 0..1 -> -1..1, newest first."""
        if self.n_hist:
            raw = torch.cat([cmd2n[:, :3], 2.0 * cmd2n[:, 3:] - 1.0], 1)
            self.hist = torch.cat([raw[:, None, :], self.hist[:, :-1]], 1)

    def obs_after_reset(self, mask=None):
        """mask (2N bool, est='cpu' only): the rows just reset; the others keep this frame's estimate in _cache."""
        self._frame_noop(mask)
        return self.obs()

    def _frame_noop(self, mask=None):
        """Refresh cached geometry without stepping physics (after a reset)."""
        if self.est == "cpu":
            return self._frame_noop_cpu(mask)
        n = self.n
        pos = self.ac.pos * FT
        C = self.ac.dcm_bn()
        vned = self.ac.v_ned() * FT
        other = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(self.dev)
        los = pos[other] - pos
        r = los.norm(dim=1)
        nose = C[:, :, 0]
        ta = _ang(nose, los)
        vh = vned[other] / vned[other].norm(dim=1, keepdim=True).clamp_min(1e-6)
        self._cache = dict(pos=pos, vned=vned, nz=self.ac.nz(), los=los, r=r, en_nose=vh, e_ta_o=ta,
                           e_aa_o=_ang(vh, los), e_ta_e=_ang(vh, -los), e_aa_e=_ang(nose, -los),
                           n_his=torch.ones_like(r), other=other, lift=torch.zeros_like(los))

    def _frame_noop_cpu(self, mask=None):
        """est='cpu': the observation of the reset packet (ObsBuilder.build right after update(reset packet): his
        acceleration EMA still 0, so his estimated lift is the 1 G one, as on the CPU). Rows outside mask (2N bool) keep
        the packet / estimate / cache of the frame just flown."""
        pos = self.ac.pos * FT
        C = self.ac.dcm_bn()
        vned = self.ac.v_ned() * FT
        pk = self._packet(pos, C, vned)
        e = self._cpu_estimate(pk)
        other = torch.arange(2 * self.n, device=self.dev).roll(self.n)
        cache = self._cpu_cache(pos, vned, pk["nz"], pk["rel"], pk["rel"].norm(dim=1), other, e)
        if mask is not None and getattr(self, "_pk", None) is not None:
            def merge(new, old):
                out = {}
                for k, v in new.items():
                    if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == mask.shape[0] and k != "other":
                        out[k] = torch.where(mask.view(-1, *([1] * (v.dim() - 1))), v, old[k])
                    else:
                        out[k] = v
                return out
            pk, e, cache = merge(pk, self._pk), merge(e, self._est), merge(cache, self._cache)
        self._pk, self._est, self._cache = pk, e, cache

    def first_obs(self):
        self._frame_noop()
        return self.obs()
