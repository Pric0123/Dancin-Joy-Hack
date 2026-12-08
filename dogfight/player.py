"""Match-day Player: our pilot on the official UDP protocol. One process for the whole match.

  python -m dogfight.player                                    # the policy in $DOGFIGHT_POLICY (pilot.match_pilot:make)
  python -m dogfight.player --log runs/match/r1.csv --listen-ip 192.168.1.3 --host-ip 192.168.1.1

Protocol exactly as the official sample player: listen 127.0.0.1:8199 for the
26-double OBS packet, send '<5f10s' (aileron, elevator, rudder, throttle, player_state, tail) to 127.0.0.1:8099;
player_state 1 after the first valid position, 2 once more than 60 packets arrived or the aircraft is already moving
(never reset). Organizer 2026-10-06: a reconnecting player must keep sending state=2 by itself, and once a round has
started the host ignores any command whose state is not 2; so a process (re)started mid-round sends 2 from its second
packet. The official player filters its own commands (process_joystick_action) client-side; we send ours unfiltered.

Round handling (rules, participant notes 2/3): the pilot starts its round clock only when lat/lon move off the initial
values (Pilot.round_time). A new round is detected only by frozen pre-start packets after motion (both aircraft at
the same altitude, lat/lon unchanged for frozen_n packets) or by a jump no aircraft could fly in the elapsed time;
a packet gap (disconnect) is NOT a new round, unless packets resume more than round_s after the motion began (the
break between rounds). rules, participant note 8: nobody may touch the machine after the start, except a manual restart once the referee
approves it (organizer 2026-10-06; leave as soon as the host receives commands again). The match does not pause, so the
process recovers alone: network errors never end it (Link), and if it dies anyway a launcher script relaunches it. While
moving, the pilot's round memory is checkpointed every 60 packets, and a process that joins a moving round without
having seen pre-start packets resumes from a fresh, position-consistent checkpoint.
Duplicate packets get the previous command again without advancing the pilot. Any exception in the pilot falls
back to a wings-level, gentle-pull command for that frame and is logged; the process never dies on a bad frame.
Imports only our package + numpy (no jsbsim at match time).
"""
import argparse
import csv
import importlib
import math
import os
import socket
import struct
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dogfight.io.packets import CMD_FMT, CMD_TAIL, OBS_FMT, OBS_SIZE, Command, obs_from_raw  # noqa: E402

FALLBACK = Command(0.0, -0.1, 0.0, 1.0)     # wings level-ish, slight pull, full throttle


def load_factory(spec):
    mod, _, attr = spec.partition(":")
    return getattr(importlib.import_module(mod), attr)


def _jump_m(a, b):
    """Rough distance (m) between two (lat, lon, alt_ft) triples."""
    dlat = math.radians(b[0] - a[0]) * 6371000.0
    dlon = math.radians(b[1] - a[1]) * 6371000.0 * math.cos(math.radians(a[0]))
    return math.sqrt(dlat * dlat + dlon * dlon + ((b[2] - a[2]) * 0.3048) ** 2)


class Player:
    def __init__(self, pilot_factory, gap_s=2.0, jump_m=2000.0, frozen_n=20, max_speed_ms=700.0, round_s=310.0,
                 ckpt=None):
        self.factory = pilot_factory
        self.pilot = pilot_factory()
        self.pilot.reset()
        self.gap_s, self.jump_m, self.round_s = gap_s, jump_m, round_s
        self.frozen_n, self.max_speed = frozen_n, max_speed_ms
        self.ckpt = ckpt
        self.static_n = 0          # consecutive packets with an unchanged lat/lon
        self.moving = False        # a round in progress
        self.t_move0 = 0.0         # when this process first saw it moving
        self.saw_frozen = False    # this process saw pre-start packets (it did not join mid-round)
        self.restore_checked = False
        self.state = 0.0
        if ckpt and os.path.exists(ckpt) and 0.0 <= time.time() - os.path.getmtime(ckpt) <= 60.0:
            self.state = 2.0       # restarted mid-match (our checkpoint is fresh): state 2 from the very first packet
        self.n_pkt = 0
        self.last_raw = None
        self.last_pos = None
        self.last_rx = None
        self.cmd = FALLBACK
        self.rounds = 0
        self.errors = 0
        self.overruns = 0
        # 2026-10-22: the 10/08 host notice says packet field 15 (n-pilot-z-norm) is now JSBSim's raw sign (down
        # positive: about -1 in level flight); our pilots learned the old host's sign (+1 level, +0.46 at the frozen
        # untrimmed IC). The sign is read once from the frozen pre-start packets (|nz| ~ 0.3-0.6, sign = convention) or,
        # for a process that joins a moving round, from the median of its first 60 moving packets (positive G dominates);
        # field 15 is then multiplied by it, so either host gives the pilot the sign it trained with.
        self.nz_sign = None
        self.nz_seen = []

    def new_round(self):
        self.pilot.reset()
        self.rounds += 1
        self.moving = False

    def step(self, data, now):
        """One received datagram -> (command to send, info dict) or None for a malformed packet."""
        if len(data) != OBS_SIZE:
            return None
        raw = struct.unpack(OBS_FMT, data)
        self.n_pkt += 1
        valid = -90.0 <= raw[0] <= 90.0 and -180.0 <= raw[1] <= 180.0
        pos = (raw[0], raw[1], raw[2])
        same = self.last_pos is not None and pos[:2] == self.last_pos[:2]
        moving_now = self.last_pos is not None and not same
        self.static_n = self.static_n + 1 if same else 0
        if valid and self.state == 0.0:
            self.state = 1.0
        if self.state == 1.0 and (self.n_pkt > 60 or moving_now):
            self.state = 2.0                   # already moving = a round in progress: 2 at once (reconnect rule)
        new = False
        if self.last_pos is not None and self.last_rx is not None:
            gap = now - self.last_rx
            if _jump_m(self.last_pos, pos) > max(self.jump_m, self.max_speed * max(gap, 1.0 / 60.0)):
                new = True                     # teleported: the host re-initialised the round
            if self.moving and gap > self.gap_s and now - self.t_move0 > self.round_s:
                new = True                     # packets resume after the round must have ended (break between rounds)
        level = abs(raw[2] - raw[22]) < 1.0                 # pre-start: both at the same altitude (openings rule)
        if self.static_n >= 10 and level:
            self.saw_frozen = True
            if abs(raw[14]) > 0.1:                         # frozen untrimmed IC: the sign is the host's convention
                sign = 1.0 if raw[14] > 0.0 else -1.0
                if sign != self.nz_sign:
                    print(f"[player] host n-pilot-z-norm convention: {'+ (old host)' if sign > 0 else '- (JSBSim raw)'} "
                          f"(frozen IC value {raw[14]:+.3f})", flush=True)
                self.nz_sign = sign
        elif self.nz_sign is None and moving_now and len(self.nz_seen) < 60:
            self.nz_seen.append(raw[14])
            if len(self.nz_seen) == 60:
                med = sorted(self.nz_seen)[30]
                self.nz_sign = -1.0 if med < -0.3 else 1.0
                print(f"[player] host n-pilot-z-norm convention from flight: median {med:+.2f} -> sign {self.nz_sign:+.0f}",
                      flush=True)
        if self.nz_sign == -1.0:
            raw = raw[:14] + (-raw[14],) + raw[15:]
        frozen = self.static_n >= self.frozen_n and level
        if frozen and self.moving:
            new = True                         # moving round -> frozen pre-start packets again
        if new:
            self.new_round()
        elif moving_now and not self.moving:
            self.moving, self.t_move0 = True, now
        if moving_now and not self.restore_checked:
            self.restore_checked = True        # this process joined a round already in progress: resume its memory
            if not self.saw_frozen and self.ckpt and hasattr(self.pilot, "restore"):
                try:
                    self.pilot.restore(self.ckpt, time.time(), obs_from_raw(raw))
                except Exception:
                    traceback.print_exc()
        self.last_rx = now
        dup = data == self.last_raw
        self.last_raw = data
        self.last_pos = pos
        info = {"dup": int(dup), "dt_ms": 0.0, "mode": getattr(self.pilot, "mode", None), "error": ""}
        if dup:
            return self.cmd, info
        t0 = time.perf_counter()
        try:
            if not all(math.isfinite(x) for x in raw):
                raise ValueError("non-finite value in the OBS packet")
            want = self.pilot.act(obs_from_raw(raw))
            if not want.finite():
                raise ValueError(f"pilot produced a non-finite command {want}")
            self.cmd = want.clipped()
        except Exception:                     # never die on a bad frame; never send NaN
            self.errors += 1
            info["error"] = traceback.format_exc(limit=1).strip().splitlines()[-1]
            self.cmd = FALLBACK
        info["dt_ms"] = (time.perf_counter() - t0) * 1000.0
        if info["dt_ms"] > 16.0:
            self.overruns += 1
        if self.moving and self.ckpt and self.n_pkt % 60 == 0 and hasattr(self.pilot, "checkpoint"):
            try:                                # round memory for a relaunched process
                self.pilot.checkpoint(self.ckpt)
            except Exception:
                pass
        info["mode"] = getattr(self.pilot, "mode", None)
        return self.cmd, info


def no_power_throttling():
    """Opt THIS process out of Windows power throttling (EcoQoS). Background processes launched without a visible
    window were parked on the 4 efficiency cores: 14 JSBSim workers ran 4x slower (measured 2026-10-05). Affects only
    the calling process; no system setting is changed. Returns True when Windows accepted it."""
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes

    class _State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    try:
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k.SetProcessInformation.restype = wintypes.BOOL
        st = _State(1, 0x1, 0)        # PROCESS_POWER_THROTTLING_EXECUTION_SPEED controlled, never throttled
        return bool(k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(st), ctypes.sizeof(st)))
    except Exception:
        return False


def no_quick_edit():
    """Turn QuickEdit off for THIS console window: a stray click starts a selection, and the next print then blocks the
    whole process until someone presses a key, which nobody may do after the start (rules, participant note 8). The registry is not
    touched. Returns True when Windows accepted it (False when there is no console, e.g. in tests)."""
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes

    try:
        k = ctypes.windll.kernel32
        k.GetStdHandle.restype = wintypes.HANDLE
        k.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        h = k.GetStdHandle(-10)       # STD_INPUT_HANDLE
        mode = wintypes.DWORD()
        if not k.GetConsoleMode(h, ctypes.byref(mode)):
            return False
        return bool(k.SetConsoleMode(h, (mode.value | 0x0080) & ~0x0040))    # ENABLE_EXTENDED_FLAGS, no ENABLE_QUICK_EDIT_MODE
    except Exception:
        return False


class Link:
    """The UDP sockets for the whole match. No network error may end the process (rules, participant note 8): a failed send is dropped
    (the host keeps flying the last command) and a failed receive re-binds. The address is retried until it binds: a fixed
    IP on an unplugged cable is not usable yet (WinError 10049), and a port held by a dying process frees itself. A long
    silence re-binds too, in case a cable pull left the socket deaf."""

    def __init__(self, listen, host, rebind_s=3.0):
        self.listen, self.host, self.rebind_s = listen, host, rebind_s
        self.errors = 0
        self.rx = None
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._bind()

    def _bind(self):
        if self.rx is not None:
            self.rx.close()
            self.rx = None
        told = False
        while True:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                s.bind(self.listen)
                break
            except OSError as e:
                s.close()
                if not told:
                    print(f"[player] cannot listen on {self.listen[0]}:{self.listen[1]} yet ({e}); retrying. "
                          f"Check the cable and the fixed IP.", flush=True)
                    told = True
                time.sleep(0.5)
        if told:
            print(f"[player] listening on {self.listen[0]}:{self.listen[1]}", flush=True)
        s.settimeout(0.5)
        self.rx = s
        self.t_active = time.perf_counter()

    def note(self, what, e):
        self.errors += 1
        if self.errors <= 5 or self.errors % 1000 == 0:
            print(f"[player] error #{self.errors} on {what}: {e}", flush=True)

    def recv(self):
        """One datagram, or None after 0.5 s of silence or a receive error."""
        try:
            data, _ = self.rx.recvfrom(4096)
        except socket.timeout:
            if time.perf_counter() - self.t_active > self.rebind_s:
                self._bind()
            return None
        except OSError as e:
            self.note("receive", e)
            self._bind()
            return None
        self.t_active = time.perf_counter()
        return data

    def send(self, payload):
        try:
            self.tx.sendto(payload, self.host)
        except OSError as e:
            self.note("send", e)



def main():
    no_power_throttling()                  # a background player must not be parked on efficiency cores
    no_quick_edit()
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", default="pilot.match_pilot:make")
    ap.add_argument("--listen-ip", default="127.0.0.1")
    ap.add_argument("--listen-port", type=int, default=8199)
    ap.add_argument("--host-ip", default="127.0.0.1")
    ap.add_argument("--host-port", type=int, default=8099)
    ap.add_argument("--log", help="optional CSV of every frame (obs, command, timing)")
    ap.add_argument("--exit-after-idle-s", type=float, default=0.0, help="exit after this long without packets (0 = never)")
    ap.add_argument("--checkpoint", default=os.path.join(os.path.dirname(__file__), "..", "runs", "match",
                                                         "pilot_state.pkl"),
                    help="round memory saved every second; a restarted process resumes from it ('' = off)")
    a = ap.parse_args()

    if a.checkpoint:
        os.makedirs(os.path.dirname(os.path.abspath(a.checkpoint)), exist_ok=True)
    player = Player(load_factory(a.pilot), ckpt=a.checkpoint or None)
    print(f"[player] {a.pilot}: listening {a.listen_ip}:{a.listen_port} -> host {a.host_ip}:{a.host_port}", flush=True)
    fh = open(a.log, "w", newline="", encoding="utf-8") if a.log else None
    w = csv.writer(fh) if fh else None
    if w:
        w.writerow(["t_wall", "pkt", "round", "dup", "dt_ms", "mode", "error"] + [f"obs{i}" for i in range(26)]
                   + ["ail", "elev", "rud", "thr", "state"])
    t_wall0 = time.perf_counter()
    link = None
    try:
        link = Link((a.listen_ip, a.listen_port), (a.host_ip, a.host_port))
        while True:
            data = link.recv()
            if data is None:
                if a.exit_after_idle_s and player.last_rx is not None and \
                        time.perf_counter() - player.last_rx > a.exit_after_idle_s:
                    break
                continue
            try:
                now = time.perf_counter()
                out = player.step(data, now)
                if out is None:
                    continue
                c, info = out
                link.send(struct.pack(CMD_FMT, c.aileron, c.elevator, c.rudder, c.throttle, player.state, CMD_TAIL))
                if w:
                    raw = struct.unpack(OBS_FMT, data)
                    w.writerow([f"{now - t_wall0:.6f}", player.n_pkt, player.rounds, info["dup"], f"{info['dt_ms']:.2f}",
                                info["mode"], info["error"]] + [repr(x) for x in raw]
                               + [f"{c.aileron:.6f}", f"{c.elevator:.6f}", f"{c.rudder:.6f}", f"{c.throttle:.6f}",
                                  int(player.state)])
                if player.n_pkt % 3600 == 0 and not player.moving:      # nothing is printed during a round
                    print(f"[player] pkt {player.n_pkt} round {player.rounds} errors {player.errors} "
                          f"overruns {player.overruns} mode {info['mode']}", flush=True)
            except Exception as e:             # a bad packet or a full disk must not end the match
                link.note("frame", repr(e))
    except KeyboardInterrupt:
        pass
    finally:
        if fh:
            fh.close()
    print(f"[player] done: {player.n_pkt} packets, {player.rounds + 1} round(s), {player.errors} errors, "
          f"{player.overruns} frames over 16 ms, {link.errors if link else 0} link errors", flush=True)


if __name__ == "__main__":
    main()
