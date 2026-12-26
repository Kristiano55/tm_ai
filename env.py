"""
TMEnv (gymnasium): one car on one map - observations, progress along the line, lap rules (stuck, off-zone,
far off line, behind ghost, timeout), mid-track starts, section failure tracking.
"""
import argparse
import copy
import faulthandler
import json
import os
import warnings
warnings.filterwarnings("ignore", message=r".*(get_schedule_fn|constant_fn).*")   # SB3 deprecation noise
import sys
import time
from collections import deque
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from tickgym import Action, Client, InputText, Lidar, Session, SessionInfo, TelemetryGroup, TickError, TransportError

import config as cfgmod
from common import *  # noqa: F401,F403
from common import _f, _cp_cuts, _wp_kind, _vocab_load, _VOCAB, _hang_file, _HANG, _P  # noqa: F401
from rewards import *  # noqa: F401,F403
import rewards as RW  # noqa: F401


class SectionTracker:
    """Per checkpoint section: how often laps that reach it fail there. With a PB/WR target line, a section where
    most laps fail switches its target to the AI's own best route through it ("ai"), and back to the PB/WR route
    when the AI gets through on that route (or on a periodic retry). Writes sections.json (read by the cars:
    difficulty input + target mode) and rebuilds the guide on every switch."""

    WINDOW, MIN_N, FAIL, RETRY_S, TRY_N = 200, 100, 0.7, 600.0, 50   # MIN_N: laps reaching a section before fallback
    # hysteresis (a section used to flip PB <-> AI every ~30 s): after a switch the target is kept >= HOLD_S, and
    # the rate must cross with a margin: to AI above FAIL + MARGIN, back to PB at <= 0.5 - MARGIN / WR_N laps on PB
    HOLD_S, MARGIN, WR_N, LOG_S = 600.0, 0.1, 5, 600.0

    def __init__(self, run_dir, cfg, n_sections):
        self.run_dir, self.cfg = Path(run_dir), cfg
        self.f = self.run_dir / "sections.json"
        self.guide = bool(cfg.get("pb_file")) and (self.run_dir / "pb_trace.npy").exists()
        self.on = self.guide and cfg.get("sec_fallback", True)
        d = read_json(self.f)
        n = max(1, int(n_sections))
        if d.get("n") != n:
            d = {}
        self.n = n
        self.out = [list(x)[-self.WINDOW:] for x in d.get("out", [[] for _ in range(n)])]
        self.mode = list(d.get("mode", ["pb"] * n)) if self.on else ["pb"] * n
        self.since = list(d.get("since", [0.0] * n))
        self.retry = list(d.get("retry", [self.RETRY_S] * n))
        self.wr = [0] * n
        self.full = (list(d.get("full", [])) + [0] * n)[:n]    # FULL laps (from the start) that reached each section
        self._fin, self._fin_t = False, 0.0                     # a full lap has been finished (no fallback before)
        self.last_write, self.last_log = 0.0, [0.0] * n
        if not self.on and "ai" in d.get("mode", []):          # fallback switched off: back to the PB/WR line
            self.write()
            if self.guide:
                build_guide(self.run_dir)
        self.write()

    def add(self, info):
        """One finished training lap (any end)."""
        if info.get("end") in ("car restarted", "gym lost"):
            return
        cp0, j = int(info.get("cp0", 0)), int(info.get("cp", 0))
        if not info.get("mid") and cp0 <= 0:
            for k in range(min(j + 1, self.n)):
                self.full[k] += 1
            if info.get("finished"):
                self._fin = True
        for k in range(max(cp0, 0), min(j, self.n)):
            self.out[k].append(0)
        if j < self.n and info.get("end") in FAIL_ENDS:
            self.out[j].append(1)
        for k in range(self.n):
            del self.out[k][:-self.WINDOW]
        for k in info.get("secs_wr") or []:
            if 0 <= k < self.n:
                self.wr[k] += 1

    def rate(self, k):
        o = self.out[k]
        return sum(o) / len(o) if len(o) >= 10 else None

    def _ai_route(self, k):
        """A real AI route through section k: a drive that completed it (sec_best_k from the CP k crossing to CP k+1,
        or a finished lap) and is not absurdly slower than your PB there (section_route)."""
        return section_route(self.run_dir, k) is not None

    def _same_road(self, k):
        """The AI's route through section k stays within NEAR_LINE of the PB's: the same road, so "back to the PB route"
        would only move the line under a car that gets through (Sapphire_A: 80 % past CP1 -> 3 % within a minute)."""
        try:
            pb, ai = np.load(self.run_dir / "pb_trace.npy"), section_route(self.run_dir, k)[2]
            c = _cp_cuts(pb)
            p, a = pb[c[k]:c[k + 1] + 1], ai[ai[:, 4] == k]
            return bool(max(np.min(np.hypot(p[:, 0] - x, p[:, 2] - z)) for x, z in a[:, [0, 2]]) < TMEnv.NEAR_LINE)
        except (OSError, ValueError, IndexError, TypeError):
            return False

    def _set(self, k, mode, why, log):
        old, self.mode[k] = self.mode[k], mode
        now = time.time()
        self.out[k], self.wr[k], self.since[k] = [], 0, now
        tgt = {"pb": "your PB/WR route", "try": "your PB/WR route (trial)", "ai": "the AI's own best route"}[mode]
        if now - self.last_log[k] >= self.LOG_S:              # at most one line per section per 10 min
            self.last_log[k] = now
            say(f"Section {k + 1} (checkpoint {k} -> {k + 1}): target is now {tgt} - {why}")
        if log:
            log(k="section", sec=k, mode=mode, old=old, why=why)

    def full_done(self):
        if not self._fin and time.time() - self._fin_t > 60:
            self._fin_t = time.time()
            self._fin = full_lap_done(self.run_dir)
        return self._fin

    def update(self, log=None):
        """Decide switches; call every few seconds. Off while the run drives its own line, and no fallback before the
        first finished FULL lap."""
        changed, now = False, time.time()
        for k in range(self.n if (self.on and not own_on(self.run_dir)) else 0):
            r, m, n_out = self.rate(k), self.mode[k], len(self.out[k])
            if now - float(self.since[k] or 0.0) < self.HOLD_S:     # just switched: keep the target for now
                continue
            if (m == "pb" and r is not None and n_out >= self.MIN_N and r > self.FAIL + self.MARGIN
                    and self.full_done() and self._ai_route(k)):
                self._set(k, "ai", f"{r:.0%} of the laps reaching it fail there", log)
                changed = True
            elif m == "ai" and (self.wr[k] >= self.WR_N or now - self.since[k] > self.retry[k]) and self._same_road(k):
                continue                            # one road: keep the AI's line
            elif m == "ai" and self.wr[k] >= self.WR_N:
                self._set(k, "pb", "the AI got through on the PB/WR route", log)
                self.retry[k] = self.RETRY_S
                changed = True
            elif m == "ai" and now - self.since[k] > self.retry[k]:
                self._set(k, "try", f"periodic retry after {self.retry[k] / 60:.0f} min", log)
                changed = True
            elif m == "try" and n_out >= self.TRY_N:
                if r is not None and r <= 0.5 - self.MARGIN:
                    self._set(k, "pb", f"retry worked ({r:.0%} fail)", log)
                    self.retry[k] = self.RETRY_S
                else:
                    self.retry[k] = min(self.retry[k] * 2, 3600.0)
                    self._set(k, "ai", f"retry failed ({r:.0%} fail); next retry in {self.retry[k] / 60:.0f} min", log)
                changed = True
        if changed:
            self.write()
            try:
                r = build_guide(self.run_dir)
                if r:
                    say(f"Target line sections: {' '.join(r[1])} (target pace {r[0] / 1000:.3f} s)")
            except Exception as e:
                say(f"Could not rebuild the target line ({str(e)[:80]})")
        elif now - self.last_write > 30:
            self.write()

    def write(self):
        self.last_write = time.time()
        rates = [self.rate(k) for k in range(self.n)]
        write_json(self.f, {"n": self.n, "mode": self.mode, "rate": [round(x, 3) if x is not None else None for x in rates],
                            "laps": [len(o) for o in self.out], "out": self.out, "since": self.since,
                            "retry": self.retry, "full": self.full, "t": time.time()})


class _NoStart(Exception):
    """No start point fits the curriculum spot: the lap starts at the spawn."""


class Curriculum:
    """Backward curriculum (OpenAI, "Learning Montezuma's Revenge from a single demonstration", 2018) for a WALL: the
    first checkpoint that fewer than WALL of the recent laps from the spawn get past (Sapphire: 93 of 61,800 past CP1).
    Once the wall has held WAIT_S, `curriculum_p` of the laps that would start at the spawn start at the last start
    point before that checkpoint instead (cars: `TMEnv._cur_pick`); each time PASS of N such laps get through, the
    start moves one point back, until it is behind the first start point = the spawn itself. Main process only;
    writes curriculum.json {cp, s, back} (cp = wall checkpoint, s = latest start allowed in m, None = right before
    the wall). IQN v1 + v2 training laps (search cars excluded, like the section tracker).
    No wall left and a PB file: the same walk back, from the finish, by PACE (cp = BIG): those laps start at the PB's own
    states and only count when they finish within PACE_MS of the PB, so the AI learns to keep the PB's speed over the end
    of the map first and then from further and further back (Sapphire_A: 76 % finish from right before the last jump, but
    its own approach never brings that speed). `pace` = its spot, kept while a wall is active."""

    # PASS: 0.5 until 2026-12-24 kept Loops hovering around one spot for hours (42-52 % there, 5-24 % just behind it); the paper: 0.2
    WINDOW, MIN_SPAWN, WALL, N, PASS, HARD = 200, 50, 0.3, 20, 0.3, 0.1
    WAIT_S = float(os.environ.get("TMAI_CUR_WAIT_S", 600))   # tests: shorter
    BIG = 10 ** 6                                   # "reached" value of a finished lap; as cp: pace practice
    PACE_MS = 400

    def __init__(self, run_dir, cfg):
        self.f = Path(run_dir) / "curriculum.json"
        self.on = float(cfg.get("curriculum_p", 0.3)) > 0 and cfg.get("algo") in ("iqn", "iqn2")
        d = read_json(self.f) if self.on else {}
        self.cp, self.s, self.back = d.get("cp"), d.get("s"), list(d.get("back") or [])
        self.pb, self.pace = pb_ms_of(cfg, run_dir) if cfg.get("pb_file") else None, d.get("pace") or {}
        self.spawn = deque(maxlen=self.WINDOW)     # how far recent spawn laps got (checkpoints, BIG = finished)
        self.res = []                               # (start m, got through) of curriculum laps at the current spot
        self.seen, self.seen_t = None, 0.0          # wall candidate + since when
        if not self.on and self.f.exists():
            self.f.unlink(missing_ok=True)          # turned off: cars stop using it

    def add(self, info):
        """One finished training lap (any end)."""
        if not self.on or info.get("end") in ("car restarted", "gym lost"):
            return
        reach = self.BIG if info.get("finished") else int(info.get("cp", 0))
        if info.get("cur") and self.cp is not None and int(info.get("cur_cp", -1)) == self.cp:
            ok = reach >= self.cp and (self.cp < self.BIG or int(info["race_ms"]) <= (self.pb or 0) + self.PACE_MS)
            self.res.append((float(info.get("cur_s", 0.0)), ok))
        if not info.get("mid") and int(info.get("cp0", 0)) <= 0:
            self.spawn.append(reach)

    def wall(self):
        """First checkpoint fewer than WALL of the recent spawn laps get past (None: enough of them finish)."""
        a = np.asarray(self.spawn)
        if len(a) < self.MIN_SPAWN or np.mean(a >= self.BIG) >= self.WALL:
            return None
        c = 1
        while np.mean(a >= c) >= self.WALL:
            c += 1
        return c

    def update(self, log=None, now=None):
        if not self.on:
            return
        now = time.time() if now is None else now
        w = self.wall() if len(self.spawn) >= self.MIN_SPAWN else self.cp     # too few laps (resume): keep the saved wall
        if w is None and self.pb and len(self.spawn) >= self.MIN_SPAWN:
            w = self.BIG
        if w != self.seen:                          # a new wall (or none) must hold WAIT_S before it counts
            self.seen, self.seen_t = w, now
        if self.seen != self.cp and now - self.seen_t >= self.WAIT_S:
            if self.cp == self.BIG:
                self.pace = {"s": self.s, "back": self.back}
            old, self.cp, self.s, self.back, self.res = self.cp, self.seen, None, [], []
            if self.cp == self.BIG:
                self.s, self.back = self.pace.get("s"), list(self.pace.get("back") or [])
                say("Curriculum: enough laps finish; practice starts at the PB's speed now begin "
                    + (f"before {self.s:.0f} m" if self.s is not None else "right before the finish")
                    + " and move back as laps keep its pace")
            elif self.cp is None:
                say(f"Curriculum off: {np.mean(np.asarray(self.spawn) >= self.BIG):.0%} of the laps from the start "
                    "line finish")
            else:
                say(f"Curriculum: laps from the start line get past checkpoint {self.cp} less than "
                    f"{self.WALL:.0%} of the time; practice starts now begin right before it and move back as laps get through")
            if log:
                log(k="curriculum", what="wall", cp=self.cp, old=old)
            self._write()
        if self.cp is None or len(self.res) < self.N:
            return
        got = float(np.mean([g for _, g in self.res[-self.N:]]))
        what = f"got past checkpoint {self.cp}" if self.cp < self.BIG else f"finished within {self.PACE_MS / 1000:g} s of the PB"
        # Every car has its own start points, new ones each time it takes a map: the middle of the starts that got through
        # (from the foremost one it only crept 1-6 m a time, never to the braking point: Loops and Wallrides 2026-12-23)
        s0 = float(np.median([x for x, ok in self.res[-self.N:] if ok or not got]))
        if got >= self.PASS and (self.s is None or self.s > 0):   # mastered from here: one start point further back
            self.back.append(self.s)
            self.s, self.res = round(s0 - 1.0, 1), []
            say(f"Curriculum: {got:.0%} of the laps from {s0:.0f} m {what}; "
                f"starting before {self.s:.0f} m now")
            if log:
                log(k="curriculum", what="back", cp=self.cp, s=self.s, got=round(got, 2))
            self._write()
        elif len(self.res) >= 3 * self.N and got < self.HARD and self.back:   # too big a step: one point forward
            self.s, self.res = self.back.pop(), []
            say(f"Curriculum: only {got:.0%} {what} from {s0:.0f} m; one start point forward again")
            if log:
                log(k="curriculum", what="forward", cp=self.cp, s=self.s, got=round(got, 2))
            self._write()

    def _write(self):
        write_json(self.f, {"cp": self.cp, "s": self.s, "back": self.back, "pace": self.pace, "t": time.time()})


def n_sections(run_dir, env_route_len=None):
    """Number of checkpoint sections (checkpoints + finish): from the PB trace if there is one."""
    try:
        return len(_cp_cuts(np.load(Path(run_dir) / "pb_trace.npy"))) - 1
    except (OSError, ValueError):
        return env_route_len


def cam_dirs(w, h, fov):
    """IQN v2 depth camera: (yaws, pitches) in degrees of a w x h ray grid, row by row (top row first):
    yaw -fov/2 .. +fov/2 left to right, pitch +15 (slightly up) .. -35 (down at the road ahead)."""
    ys = np.linspace(-fov / 2.0, fov / 2.0, int(w))
    ps = np.linspace(15.0, -35.0, int(h))
    return [float(y) for p in ps for y in ys], [float(p) for p in ps for y in ys]


CAM_RANGE = 150.0


def cut_loops(path, cell=4.0, gap=20):
    """Drop the loops of a driven path: when it comes back within ~one grid cell of where it was more than `gap`
    points earlier (fell back / slid back and re-climbed), everything in between is cut. A line through a fall
    would pay falling as forward progress."""
    out, seen = [], {}
    for p in np.asarray(path, dtype=np.float64):
        c = tuple(np.floor(p / cell).astype(int))
        j = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    k = seen.get((c[0] + dx, c[1] + dy, c[2] + dz))
                    if k is not None and k < len(out) and len(out) - k > gap and (j is None or k < j):
                        j = k
        if j is not None:
            for q in out[j + 1:]:
                seen.pop(tuple(np.floor(q / cell).astype(int)), None)
            out = out[:j + 1]
        else:
            out.append(p)
        seen.setdefault(c, len(out) - 1)
    return np.asarray(out)
# Depth picture (depth_view, PPO only; tickgym 1.2+): a small 32 x 8 image of the collision world ahead,
# rendered from the car's roof, looking a little down. Each pixel = how close the first surface is (log scale,
# 1 = right in front, 0 = nothing within DEPTH_R). Appended at the END of the non-lidar block (new inputs start at 0
# weight = same driving after the conversion).
DEPTH_W, DEPTH_H, DEPTH_FOV, DEPTH_R = 32, 8, 140.0, 150.0
DEPTH_POS, DEPTH_LOOK = (0.0, 1.2, 0.0), (0.0, -0.15, 1.0)
N_DEPTH = DEPTH_W * DEPTH_H


def depth_on(cfg):
    """Whether this config's cars feed the depth picture (PPO only; IQN keeps its layout)."""
    return bool(cfg.get("depth_view", False)) and cfg.get("algo") not in ("iqn", "iqn2")


def depth_ok():
    """tickgym can render (1.2+)."""
    import tickgym
    return hasattr(tickgym, "look_rotation")


# Recall (optional, PPO only, new runs): what the car did 0.5 / 1.0 / 1.5 / 2.0 s ago. Per sample: sideways speed / 30,
# yaw rate / 5, steer sent / 127, speed / 100. Placed after the surface block, before the depth picture.
N_RECALL = 16


def recall_on(cfg):
    """Whether this config's cars feed the recall block (PPO only; IQN v2 never)."""
    return bool(cfg.get("_recall")) and cfg.get("algo") != "iqn2"


# Second material page (surf_more, new runs, PPO + IQN v1): one-hot per wheel + the same SURF_RAYS as the first
# material block, over 16 more slots for the ids that are "other" on the (full) first page. After recall, before depth.
N_SURF2 = (4 + 10) * (N_SURF + 1)       # 4 wheels + len(TMEnv.SURF_RAYS) rays


def surf2_on(cfg):
    """Whether this config's cars feed the second material page (PPO + IQN v1; IQN v2 never)."""
    return bool(cfg.get("_surf2")) and cfg.get("algo") != "iqn2"


# Grip inputs (grip_inputs, new runs, PPO + IQN v1; tickgym 1.3 / TICK 3.6 runtime fields): how far the tyres slide past
# their grip (slip_excess_ratio), how many wheels sank into a soft surface at the peak, and the brake malus (how long
# ago it started / ends). After the second material page, before depth. Zero with extra_obs off or an older tickgym.
N_GRIP = 4


def _tick_age(a):
    """A '*_tick_age' field as 1 (just now) .. 0 (2 s ago or longer, or never: negative)."""
    return 0.0 if a < 0 else float(max(0.0, 1.0 - a / 200.0))


def grip_on(cfg):
    """Whether this config's cars feed the grip inputs (PPO + IQN v1; IQN v2 never)."""
    return bool(cfg.get("_grip")) and cfg.get("algo") != "iqn2"


def fit_layout(cfg, model):
    """cfg with depth_view, _recall, _surf2 and _grip matching a saved PPO model's input layout (driving / transfer of models
    trained with or without the recall block, the second material page and the depth picture, whatever Settings say)."""
    n = int(model.observation_space.shape[0])
    for rec in (0, 1):
        for s2 in (0, 1):
            for gr in (0, 1):
                for dep in (0, 1):
                    if n == TMEnv.N_BASE + rec * N_RECALL + s2 * N_SURF2 + gr * N_GRIP + dep * N_DEPTH + 41 + N_PRIV:
                        return dict(cfg, depth_view=bool(dep), _recall=bool(rec), _surf2=bool(s2), _grip=bool(gr))
    return dict(cfg, depth_view=False, _recall=False, _surf2=False, _grip=False)


fit_depth = fit_layout                  # old name, same behaviour (callers keep working)


# Search (branch save / restore): per-lap attributes step() changes, deep-copied at branch_save and put back by every
# branch_restore. tests/test_branch.py fails when step / reset / their helpers write an attribute listed in neither set.
BRANCH_STATE = ("_s", "_tick", "phi", "hist", "s4", "_rdq", "_scan", "_scan_n", "_lid", "_lid_mat", "_depth",
                "_last_obs", "_last_t", "_dfin", "_smax", "_smax_n", "_wr_max", "_prev_lv", "acts", "air", "ast",
                "cov_max", "cov_spd", "di", "fall", "far", "hits", "mem", "nbuf", "pbuf", "sbuf", "off_dy", "off_dy_s",
                "off_line", "pa", "pa_old", "prev_speed", "rsteps", "rsum", "sec_wr", "seg0", "since_hit", "slow",
                "stall", "taken", "vcp_i", "why", "_seg_k", "_seg_phi", "np_random")
# not restored: statistics (fails, tloss, tm), the gym, and what only reset / the loaders set (fixed in a lap)
BRANCH_IGNORE = ("fails", "tloss", "tm", "g", "_branch", "branched", "trial", "W", "_ca_m", "_cprof_key",
                 "_depth_rot", "_depth_warned", "_fr_built", "_line_m", "_pbprof_key", "_prefix", "_prefix_path",
                 "_prof_m", "_ramp_m", "_sec_m", "_src_acts", "_src_path", "_starts_line", "champ_ms", "cov_s0",
                 "cp0", "cp_arc", "cprof", "dense", "gspd", "guide", "hit_factor", "limit", "np_n", "own", "pb_cut",
                 "pb_dense", "pbprof", "prof", "pscale", "sec_mode", "sec_rate", "shake_n", "start_i", "start_s",
                 "starts", "vcp_s", "vcp_t", "spawn_next", "cur", "_cur_m", "cur_lap",
                 "join", "roll", "back", "retried", "gained", "top")


def open_session(cfg):
    """The map in TICK. cfg["_sid"]: the id under which another car left it open (cars.OpenMaps), used when TICK still has it."""
    c = Client(timeout=60)
    if cfg.get("_sid"):
        try:
            return Session(c, SessionInfo(cfg["_sid"], c.status().endpoint, c.session(cfg["_sid"]).session.map))
        except TickError as e:                   # closed meanwhile (idle too long, TICK restarted)
            say(f"TICK no longer has this map open ({str(e)[:80]}): opening it again")
    return c.open_map(cfg["map"])


def mirror_inputs(recall=False, surf2=False, grip=False):
    """The same moment on the left-right mirrored map: (perm, sign), mirrored inputs = inputs[perm] * sign (IQN v1 layout:
    _obs + the 41 lidar rays). A mirrored steer is just the opposite level. tests/test_mirror.py checks every input."""
    E, w = TMEnv, N_SURF + 1
    ex, n = N_BASE0 + len(EXTRA_NAMES), E.N_BASE + recall * N_RECALL + surf2 * N_SURF2 + grip * N_GRIP
    perm, sign = np.arange(n + 41), np.ones(n + 41, np.float32)

    def swap(a, b, m=1):
        perm[a:a + m], perm[b:b + m] = np.arange(b, b + m), np.arange(a, a + m)

    def wheels(c, m=1):                                     # fl, fr, rl, rr: m inputs each
        swap(c, c + m, m)
        swap(c + 2 * m, c + 3 * m, m)

    ray = {i: 31 - i for i in range(32)} | {38: 39, 39: 38}  # the fan, the two sideways up rays

    def rays(c):                                            # material one-hots of SURF_RAYS
        for j, i in enumerate(E.SURF_RAYS):
            perm[c + j * w:c + (j + 1) * w] = np.arange(w) + c + E.SURF_RAYS.index(ray.get(i, i)) * w

    sign[[1, 5, 6, 7]] = -1                                 # sideways speed, yaw + roll rate, roll
    wheels(10), wheels(14)                                  # contact, slipping
    sign[[18, 20, 24]] = -1                                 # steer, the last two steers sent
    sign[E.LOOK_OFF:N_BASE0:2] = -1                         # route ahead: angles
    sign[N_BASE0] = -1                                      # extras: sideways acceleration, wheel spin, line offset + angle
    wheels(N_BASE0 + 3)
    sign[[N_BASE0 + EXTRA_NAMES.index(k) for k in ("line_offset", "line_angle")]] = -1
    sign[ex:ex + 2 * len(E.PREVIEW):2] = -1
    c = ex + 2 * len(E.PREVIEW)                             # short history: sideways speed, yaw rate, speed
    sign[c:c + 3 * E.N_HIST:3] = sign[c + 1:c + 3 * E.N_HIST:3] = -1
    c = ex + E.N_MEM                                        # 3D line ahead, 3 older actions
    sign[c:c + 3 * E.PATH3D:3] = sign[c + 3 * E.PATH3D:c + E.N_PATH:4] = -1
    c = E.DIFF_COL + 1                                      # surfaces: wheel material, wheel gameplay, rays, ice
    wheels(c, w), wheels(c + 4 * w, w), rays(c + 8 * w)
    wheels(E.N_BASE - E.N_ICE), wheels(E.N_BASE - E.N_ICE + 4)
    c = E.N_BASE
    if recall:                                              # sideways speed, yaw rate, steer, speed
        for j in range(3):
            sign[c + j:c + N_RECALL:4] = -1
        c += N_RECALL
    if surf2:
        wheels(c, w), rays(c + 4 * w)
    for i, j in ray.items():
        perm[n + i] = n + j
    return perm, sign


class TMEnv(gym.Env):
    """One car on one map. Action = (steer level, throttle mode)."""

    LOOK = (10, 25, 50, 90, 140)      # route lookahead in metres
    PREVIEW = (15, 30, 45, 60, 80, 100, 130, 160, 200, 250)    # track memory: where the line goes, far ahead
    N_HIST = 5                            # short memory: the last 5 decisions' slide / rotation / speed
    N_MEM = 2 * len(PREVIEW) + 3 * N_HIST
    PATH3D = 40                           # Linesight-style: 40 line points, every 10 m, x/y/z in the car frame
    N_PATH = 3 * PATH3D + 12              # + 3 more previous actions (5 in total)
    NEAR_LINE = 15.0                      # m (horizontal): closer than this the car is "on" the reference line
    FAR_LINE, FAR_TICKS = 40.0, 800       # end a lap after 8 s continuously further than 40 m off the line
    STALL_TICKS = 400                     # on the line, moving, but no progress along it: 4 s grace
    NP_TICKS, NP_M = 400, 5.0             # "no progress": < 5 m gained along the line in 4 s ends the lap (stuck)
    _ARCS = np.array(LOOK + PREVIEW + tuple(10.0 * k for k in range(1, PATH3D + 1)))
    N_DIFF = 1                            # how often laps fail in the current section (0..1)
    WHEELS4 = ("fl", "fr", "rl", "rr")
    SURF_RAYS = (32, 33, 34, 35, 14, 15, 16, 17, 13, 18)   # 4 downward rays + 6 centre fan rays: surface ahead
    N_ICE = 11                            # per wheel icing state + blend, front/rear icing grip, any wheel on ice/snow
    N_SURF_IN = 4 * (N_SURF + 1) * 2 + len(SURF_RAYS) * (N_SURF + 1) + N_ICE   # surface block (last non-lidar inputs)
    N_BASE = N_BASE0 + len(EXTRA_NAMES) + N_MEM + N_PATH + N_DIFF + N_SURF_IN   # non-lidar features
    DIFF_COL = N_BASE0 + len(EXTRA_NAMES) + N_MEM + N_PATH                       # where the difficulty input sits
    LOOK_OFF = 28                         # where the lookahead features start

    @classmethod
    def path_x(cls, n):
        """Input numbers of the sideways place of the line 10, 20 .. 10 n m ahead."""
        return N_BASE0 + len(EXTRA_NAMES) + cls.N_MEM + 3 * np.arange(n)

    def __init__(self, cfg, run_dir=None, shorten=True, role="training"):
        # every term the reward code knows; Settings only has the minimal set (+ ghost, wall hit), the legacy terms
        # are 0 unless the run has frozen weights (rewards.json: old runs, minimal-preset runs)
        self.W = {k: float(cfg.get(k, 0.0)) for k in cfgmod.ALL_TERMS}
        fw = run_rewards(run_dir)
        if fw:
            self.W.update({k: float(fw.get(k, 0.0)) for k in cfgmod.ALL_TERMS})
        lg = fw or {}                                 # settings only legacy terms used (VCPs, coverage stretches)
        self.iqn = cfg.get("algo") in ("iqn", "iqn2")   # IQN charges failure itself: no give-up penalty here
        self.iqn2 = cfg.get("algo") == "iqn2"           # IQN v2: depth camera, fixed minimal rules, frontier starts
        self.ghost_in = bool(cfg.get("_ghost_in", True))   # IQN v1 new runs: False = ghost entries of the obs are 0
        self.STEER = STEER_LEVELS[cfg["steer_mode"]]
        if self.iqn and int(cfg.get("_iqn_levels") or 21) != len(self.STEER):     # finer IQN steering (new runs)
            self.STEER = steer_levels(int(cfg["_iqn_levels"]), cfg["steer_mode"])
        self.slug, self.pool_car = cfg.get("_slug") or None, bool(cfg.get("_pool"))   # base / pool map tags
        self.pnorm, self.pscale = float(cfg.get("_pnorm") or 0.0), 1.0     # map-neutral progress (base runs)
        self.cut_behind = 0.0 if self.iqn2 else float(cfg["cut_behind_s"])   # IQN v2: never cut laps short
        self.ghost_window = float(cfg["ghost_window_s"])
        self.vcp_every = float(lg.get("vcp_every_s", 0.0))
        self.vcp_s, self.vcp_t, self.vcp_i = np.zeros(0), np.zeros(0), 0
        self.tf = cfg["ticks_per_step"] / 5.0          # per-step costs are scaled so they mean the same per second
        self.run_dir, self.role, self.shorten = (Path(run_dir) if run_dir else None), role, shorten
        self.dense, self._line_m, self.prof, self._prof_m, self.champ_ms = None, None, None, None, None
        self.phi, self._prev_lv, self.since_hit, self.air = 0.0, None, 20, 0
        self.hist = []
        self.extra = bool(cfg["extra_obs"])
        self.lidar_every = max(1, int(cfg.get("lidar_every", 1)))    # >1: scan every N steps, reuse it in between
        self.depth = depth_on(cfg)
        self.recall_on = recall_on(cfg)
        self._rlag = max(1, round(0.5 / (cfg["ticks_per_step"] * 0.01)))     # car steps per 0.5 s
        self._rdq = deque(maxlen=4 * self._rlag + 1)                          # recall samples, one per car step
        self.surf2 = surf2_on(cfg)
        self.grip = grip_on(cfg)
        self.N_BASE = (TMEnv.N_BASE + (N_RECALL if self.recall_on else 0) + (N_SURF2 if self.surf2 else 0)
                       + (N_GRIP if self.grip else 0) + (N_DEPTH if self.depth else 0))
        # recall, material page 2, grip inputs, depth picture end the non-lidar block
        self._depth, self._depth_warned = np.zeros(N_DEPTH, np.float32), False
        self._scan, self._scan_n = None, 0
        self.tm = {"tick": 0.0, "obs": 0.0, "env": 0.0, "n": 0}        # time spent per part, this lap (profiling)
        self.groups = GROUPS_EXTRA if self.extra else GROUPS
        self.gspd = None
        self.mid_p = (float(cfg["frontier_p"] if self.iqn2 else cfg["iqn_mid_start_p"] if self.iqn else cfg["mid_start_p"])
                      if role == "training" else 0.0)
        # backward curriculum (Curriculum, main process): share of would-be spawn laps that start before the wall
        self.cur_p = float(cfg.get("curriculum_p", 0.3)) if role == "training" and self.iqn else 0.0
        self.join = 0.0                            # 0..1 how much the run is missing "joining" (adapt.json, read at reset)
        self.cur, self._cur_m, self.cur_lap = None, None, None     # cur_lap: curriculum lap = its start point (m), else None
        self._src_acts, self._src_path, self._prefix, self._prefix_path = [], [], [], []   # IQN v2 frontier
        self._smax, self._smax_n, self._fr_built, self._dfin = 0.0, 0, 0.0, 1e9
        self.mid_every = max(20, int(cfg["mid_start_every_s"] * 100 / cfg["ticks_per_step"]))
        self.spawn_next = False                 # set by the car process: next lap starts at the spawn (IQN greedy lap)
        self.trial, self.branched, self._branch = False, False, None   # search: branch save / restore (car_worker)
        # mid-start shake (training only): after restoring a start point, drive 0..mid_jitter_s of the snapshot's last
        # action + steering noise, so the same snapshot doesn't hand every lap the identical state. 0 = off (old)
        # iqn2: no shake (its frontier start prefix would miss the shake steps)
        self.on_line_only = bool(cfg.get("progress_on_line_only", True))   # no progress paid > NEAR_LINE off the line
        self.fall_end_s = float(cfg.get("fall_end_s", 1.0))   # end the lap this long on the ground below the line (0 = off)
        self.jit_s = float(cfg.get("mid_jitter_s", 0.5)) if role == "training" and cfg.get("algo") != "iqn2" else 0.0
        self.jit_steer = float(cfg.get("mid_jitter_steer", 25.0))
        self.shake_n = 0
        self.starts, self.fails, self._ca_m, self.start_i, self.acts = [], np.zeros(0), "unset", None, []
        self.start_focus = float(cfg.get("start_focus", 0.5))
        self.tloss, self._seg_k, self._seg_phi = np.zeros(0), None, 0.0
        # retry after a crash (iqn_retry): snapshots of this lap, the start point it left for the next lap, this lap is one
        self.retry_p = float(cfg.get("iqn_retry", 0.0)) if self.iqn and not self.iqn2 and role == "training" else 0.0
        self.roll, self.back, self.retried, self.gained, self.top = [], None, False, False, (0.0, 0)
        self._starts_line = "unset"
        self.has_pb = bool(cfg.get("pb_file")) and self.run_dir is not None and (self.run_dir / "pb_trace.npy").exists()
        self.own = own_on(self.run_dir) if self.has_pb else False
        self.guide = self.has_pb and not self.own   # the PB is the target (until the run drives its own line)
        self.cprof, self._cprof_key = None, None
        self.pbprof, self._pbprof_key = None, None     # PB pace on the current line (start points' time loss, PB runs)
        self.cp_arc, self.off_line, self.far, self.pbuf, self.nbuf = None, 0.0, 0, [], []
        self.off_dy = self.off_dy_s = 0.0       # height to the matched line point (abs / signed: < 0 = below it)
        self.fall = 0
        self.hit_factor, self._ramp_m = 1.0, None
        self.stall, self.cp0, self.seg0, self.sec_wr, self._wr_max = 0, 0, None, [], 0.0
        self.sec_rate, self.sec_mode, self._sec_m, self.pb_dense, self.pb_cut = [], [], None, None, None
        # coverage (novelty -> speed focus): per cov_len-m stretch of the line, how well the AI knows it (0..1),
        # sent by the main process (Coverage in CarPool). Training cars of map runs only.
        self.cov_on = role == "training" and not self.pool_car and not self.slug
        self.cov_len = max(5.0, float(lg.get("cov_len", 25)))
        self.cov_known, self.cov_wks = np.zeros(0), np.zeros(0)
        self.cov_s0, self.cov_max, self.cov_spd = 0.0, 0.0, {}

        self.session = open_session(cfg)
        mi = getattr(getattr(self.session, "info", None), "map", None)
        self.map_uid = getattr(mi, "map_uid", None)
        if self.map_uid:
            remember_map(self.map_uid, cfg["map"], getattr(mi, "sha256", None), self.run_dir)
        # 32-ray level fan, 4 downward rays (drops/gaps), 5 forward-up rays (ceilings, overhangs)
        fan = Lidar.fan(rays=32, fov_degrees=180, range_m=120)
        down = Lidar.directions([0, 0, 0, 0], [-4, -12, -25, -45], range_m=40)
        up = Lidar.directions([0, 0, 20, -20, 0], [10, 25, 15, 15, 45], range_m=40)
        rays = fan.rays + down.rays + up.rays
        self.cam_n = 0
        if self.iqn2:                                 # depth camera: a grid of rays, read by a CNN (iqn.IQN2Net)
            cam = Lidar.directions(*cam_dirs(cfg["cam_w"], cfg["cam_h"], cfg["cam_fov"]), range_m=CAM_RANGE)
            self.cam_n = len(cam.rays)
            rays = rays + cam.rays
        self.lidar = Lidar(rays)
        self.ray_range = np.array([r.range_m for r in self.lidar.rays], dtype=np.float32)
        self._connect()
        self.keep = "_sid" in cfg                # the map stays open in TICK when this car leaves it (cars.OpenMaps)
        self._drop_snapshots()                   # left by a car that died here: a map holds at most 64

        # Fallback route (until a reference line exists): start -> centre of each checkpoint.
        start = np.asarray(self.g.map.start_position, dtype=np.float64)
        targets, self.dropped_wp = map_targets(self.g.map, start)
        self.route = np.vstack([start] + targets)
        seg = np.diff(self.route, axis=0)
        self.seg_len = np.maximum(np.linalg.norm(seg, axis=1), 1e-3)
        self.seg_dir = seg / self.seg_len[:, None]
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.lap_len = float(self.cum[-1])
        self.n_seg = len(self.seg_len)
        self.multilap = self.g.map.lap_count > 1

        self.ticks = cfg["ticks_per_step"]
        self.max_ticks = int(cfg["max_lap_seconds"] * 100)
        # throttle: gas / coast / brake (+ gas+brake with gas_brake; PPO only, IQN keeps 3 modes)
        self.n_modes = (int(cfg.get("_iqn_modes") or 3) if self.iqn else (4 if cfg.get("gas_brake", True) else 3))
        # analog steering (PPO): action [steer -1..1, mode]; else [steer level, mode]
        self.analog = bool(cfg.get("analog_steer", True)) and not self.iqn
        self.nvec = [len(self.STEER), self.n_modes]
        self.action_space = action_space(self.nvec, self.analog)
        self.priv = not self.iqn                     # privileged inputs for PPO's value net (after the lidar)
        self.pb_ms = float(cfg.get("pb_seconds") or 0) * 1000.0
        # IQN v2 layout: [floats (N_BASE + 41 lidar)] [camera distances (cam_n)] [camera surfaces (cam_n)]
        self.n_float = self.N_BASE + len(self.lidar.rays) - self.cam_n
        self.observation_space = spaces.Box(-10.0, 10.0, (self.N_BASE + len(self.lidar.rays) + self.cam_n
                                                          + (N_PRIV if self.priv else 0),), np.float32)
        self._last_obs = np.zeros(self.observation_space.shape, np.float32)

    def _paid_dp(self, dp, speed):
        """Progress paid this step: the metres driven, always in full, + a skipped stretch at <= 5 m per step (a flat 10 m
        per step paid nothing for going faster than 200 m/s: Sapphire_A lifted and braked for free); a backward jump costs once, at most 10 m
        (IQN v2: in full, so falling back down the track is as bad as the metres it loses)."""
        if dp >= 0:
            return min(dp, speed * self.ticks / 100.0 + 5.0)
        return dp if self.iqn2 else max(dp, -10.0)

    # --- mid-track starts (curriculum) ----------------------------------------------------------
    def _global_progress(self, pos, taken):
        """Progress at an arbitrary point (no forward search window), also resets the search index."""
        if self.dense is not None:
            pts = self.dense[0]
            self.di = max(0, int(np.argmin(np.linalg.norm(pts - pos, axis=1))) - 5)
        else:
            self.di = 0
        return self._progress(pos, taken)

    def _build_starts(self):
        """Replay the champion's inputs once and snapshot the car every few seconds along its lap.
        The physics is deterministic, so every snapshot is exactly the champion's state at that tick."""
        if not self.run_dir or (self.mid_p <= 0 and not self.cur):
            return
        f = self.run_dir / "champion_actions.json"
        if self.iqn2 and not f.exists():        # IQN v2: before a champion, start along the furthest drive so far
            f = self.run_dir / "frontier_actions.json"
        try:
            m = os.path.getmtime(f)
        except OSError:
            m = None
        done = bool(self.champ_ms) or (self.run_dir / "best_run.json").exists()   # the AI has finished a lap
        if self.iqn2 and m is not None:
            done = True                          # the frontier drive is the start-point source, finished or not
        if not done and not self.guide:         # no PB and no finished lap yet: learn the start first
            return
        m = (f.name, m)
        # with your PB: start points along the PB's states from the beginning, so the sections after a hard spot get
        # practice while the hard spot itself is being learned (Shemesh: 12887 laps, none past CP1)
        if (m, self.own) == self._ca_m:          # rebuild on a new champion lap or an own-line switch
            return
        if (self.iqn2 and f.name == "frontier_actions.json" and self.starts and self._ca_m != "unset"
                and self._ca_m[0][0] == f.name and time.time() - self._fr_built < self.FR_REBUILD_S):
            return                               # the frontier moves often early on: replaying it costs time
        self._ca_m = (m, self.own)
        acts = read_json(f).get("acts") or [] if m else []
        old = [st["snap"] for st in self.starts]
        self.starts, self.fails = [], np.zeros(0)
        try:
            if old:
                self.g.discard(*old)
        except Exception:
            pass
        try:
            limit = max(4, getattr(self.g.info, "max_snapshots_per_session", 64) - 2 - (self.ROLL + 1 if self.retry_p else 0))
            if len(acts) < 2 * self.mid_every:
                acts = []
            self.g.reset(seed=0)
            pa = np.zeros(8)
            pb_only = not acts and self.guide and not self.iqn2          # no champion lap yet: PB route only
            pb_too = self.guide or self.has_pb and self.iqn      # IQN on its own line too: pace practice starts at the PB's states
            if pb_only:
                acts = []
            else:
                limit //= (2 if pb_too else 1)
            src = acts[:-self.mid_every // 2]
            every = self.mid_every
            if len(src) > every * limit:                      # long drives: spread the snapshots over all of it
                every = int(np.ceil(len(src) / limit))
            t0 = self.g.reset(seed=0)
            self._src_acts, self._src_path = [tuple(a) for a in acts], [list(t0.vehicle.position)]
            if self.recall_on:
                self._recall_fill(t0)
            off = int(self.np_random.integers(0, every)) if self.jit_s > 0 else 0   # new spots per rebuild
            for i, (steer, mode) in enumerate(src):
                t = self.g.step(self.ticks, steer=int(steer), accelerate=int(mode) in GAS, brake=int(mode) in BRAKE)
                pa = np.concatenate([[steer / 127.0], MODE_VEC[int(mode)], pa[:4]])
                self._recall_push(t, steer / 127.0)
                if self.iqn2:
                    self._src_path.append(list(t.vehicle.position))
                if t.finished:
                    break
                if (i + 1 + off) % every == 0 and len(self.starts) < limit:
                    self.starts.append({"snap": self.g.snapshot(), "taken": int(t.race.checkpoints_taken),
                                        "speed": float(t.vehicle.speed), "pa": pa.copy(), "n": i + 1,
                                        "pos": np.asarray(t.vehicle.position, dtype=np.float64)})
                    if self.recall_on:
                        self.starts[-1]["recall"] = list(self._rdq)
            if pb_too:                          # plus start points along your PB (its states, not its inputs)
                pb = self.run_dir / "pb_trace.json"
                rec = InputText.read(read_json(pb).get("file", "")) if pb.exists() else None
                if rec:
                    self._starts_from_record(rec, limit)
            self.fails = np.zeros(len(self.starts))
            self._starts_line = "unset"
            self._fr_built = time.time()
            mk = self.run_dir / "starts_logged.json"          # log once per rebuild, not once per car
            seen = read_json(mk)
            if self.starts and (self.role != "training" or "m" not in seen or seen["m"] != list(m)):
                if self.role == "training":
                    write_json(mk, {"m": m})
                say(f"[{self.role}] {len(self.starts)} mid-track start points built "
                    + ("(along your PB/WR)" if pb_only else "(champion lap + your PB)" if pb_too
                       else "(champion lap, its own line)" if self.own else "(champion lap)"))
        except (TransportError, TimeoutError, ConnectionError):   # TICK hiccup: reset() reconnects, the next lap builds again
            self.starts, self.fails, self._ca_m = [], np.zeros(0), None
            raise
        except Exception:                       # snapshots unsupported / limit reached: train without
            keep = self.starts[:len(self.fails)] if len(self.fails) else []
            try:                                # free the snapshots taken before the failure
                drop = [st["snap"] for st in self.starts[len(keep):]]
                if drop:
                    self.g.discard(*drop)
            except Exception:
                pass
            self.starts = keep

    SHAKE_MODE_P = {3: (0.6, 0.25, 0.15), 4: (0.6, 0.2, 0.1, 0.1)}     # random shake modes: mostly gas

    def _shake(self, st, t0):
        """0..mid_jitter_s of driving after a restored start point: the snapshot's last action (st["pa"]) with
        N(0, mid_jitter_steer) steering noise and a 15 % chance per step of a random (gas-biased) throttle mode. No reward
        or stats: the lap starts from the final state (pa / pa_old / prev_speed / taken). If the shake finishes, gets
        slow (< 1.5 m/s) or passes the next checkpoint, the start point is restored again without shake."""
        rng = self.np_random
        n = int(round(rng.random() * self.jit_s * 100.0 / self.ticks))
        if n <= 0:
            return t0
        pa, pa_old = st["pa"].copy(), getattr(self, "pa_old", np.zeros(12)).copy()
        dq0 = deque(self._rdq, maxlen=self._rdq.maxlen)          # recall history before the shake
        base = float(pa[0]) * 127.0
        mv = pa[1:4]
        mode0 = next((m for m in range(self.n_modes) if np.array_equal(MODE_VEC[m], mv)), 0)
        pm = np.asarray(self.SHAKE_MODE_P.get(self.n_modes, (1.0,) + (0.0,) * (self.n_modes - 1)))
        t = t0
        for _ in range(n):
            steer = int(np.clip(np.round(base + rng.normal(0.0, self.jit_steer)), -127, 127))
            mode = int(rng.choice(self.n_modes, p=pm / pm.sum())) if rng.random() < 0.15 else mode0
            t = self.g.step(self.ticks, steer=steer, accelerate=mode in GAS, brake=mode in BRAKE)
            pa_old = np.concatenate([pa[4:8], pa_old[:8]])
            pa = np.concatenate([[steer / 127.0], MODE_VEC[mode], pa[:4]])
            self._recall_push(t, steer / 127.0)
            slowed = float(t.vehicle.speed) < 1.5 <= float(st["speed"])  # a slow start point (hairpin) may stay slow
            if t.finished or int(t.race.checkpoints_taken) != int(st["taken"]) or slowed:
                self._rdq = dq0
                return self.g.restore(st["snap"])         # shook into trouble: plain start point instead
        self.shake_n = n
        self.pa, self.pa_old = pa, pa_old
        self.prev_speed, self.taken = float(t.vehicle.speed), int(t.race.checkpoints_taken)
        return t

    def _starts_from_record(self, rec, limit):
        acts = sorted((Action(max(0, int(a.tick)), a.kind, a.value) for a in rec), key=lambda a: a.tick)
        t0 = self.g.reset(seed=0)
        if self.recall_on:
            self._recall_fill(t0)
        rsteer, on = 0.0, {}                        # last steer input seen, gas / brake held
        i, n0, pa = 0, len(self.starts), np.zeros(8)
        every, m = self.mid_every, 1
        try:                                        # long PB: spread the snapshots over all of it
            fit = int(np.ceil(np.load(self.run_dir / "pb_trace.npy")[-1, 3] / self.ticks / limit))
            every = max(every, fit)
            if self.iqn and not self.iqn2:          # short PB: use the free snapshots, m - 1 "fine" points in between
                m = max(1, every // max(int(self.FINE_S * 100 / self.ticks), fit))
                every //= m
        except (OSError, ValueError, IndexError):
            pass
        k = int(self.np_random.integers(0, every * m)) if self.jit_s > 0 else 0   # random offset per rebuild
        while len(self.starts) - n0 < limit:
            hi = self.g.next_tick + self.ticks
            win = []
            while i < len(acts) and acts[i].tick < hi:
                win.append(acts[i])
                i += 1
            for a in win:
                kind = str(getattr(a.kind, "name", a.kind)).lower()            # tickgym: InputActionKind.STEER
                if kind.endswith("steer"):                                      # float_steer: a fraction (action keys)
                    rsteer = float(a.value) / 127.0 if kind == "steer" else float(a.steering)
                else:
                    on[kind[:5]] = bool(a.value)                               # "accel...", "brake"
            t = self.g.step(self.ticks, win)
            self._recall_push(t, rsteer)
            mode = (min(3, self.n_modes - 1) if on.get("accel") else 2) if on.get("brake") else 0 if on.get("accel") else 1
            pa = np.concatenate([[rsteer], MODE_VEC[mode], pa[:4]])
            k += 1
            if t.finished or t.race.race_tick > 60000:
                break
            if k % every == 0:
                self.starts.append({"snap": self.g.snapshot(), "taken": int(t.race.checkpoints_taken),
                                    "speed": float(t.vehicle.speed), "pa": pa.copy(), "pb": True,   # as the car was: a
                                    "fine": k // every % m != 0,
                                    # shake with straight wheels and gas ended every slide before the AI got the car
                                    "pos": np.asarray(t.vehicle.position, dtype=np.float64)})
                if self.recall_on:
                    self.starts[-1]["recall"] = list(self._rdq)
        if self.starts and self.starts[-1].get("pos") is not None and len(self.starts) - n0 > 1:
            self.g.discard(self.starts.pop()["snap"])    # skip the one right before the finish (free its snapshot)

    # --- per-section bookkeeping (failure rates, target fallback, best segment per section) ----------------
    def _read_sections(self):
        """sections.json (written by the trainer): failure rate and target mode ("pb" / "ai" / "try") per section."""
        if not self.run_dir:
            return
        f = self.run_dir / "sections.json"
        try:
            m = os.path.getmtime(f)
        except OSError:
            return
        if m == self._sec_m:
            return
        d = read_json(f)
        self._sec_m = m
        self.sec_rate = [float(x or 0.0) for x in d.get("rate", [])]
        self.sec_mode = list(d.get("mode", []))
        if self.guide and self.pb_dense is None and "ai" in self.sec_mode:
            try:
                pb = np.load(self.run_dir / "pb_trace.npy")
                self.pb_dense, self.pb_cut = pb[:, :3], _cp_cuts(pb)
            except (OSError, ValueError):
                pass

    def _difficulty(self):
        k = int(self.taken)
        return float(self.sec_rate[k]) if 0 <= k < len(self.sec_rate) else 0.0

    def _pb_off(self, pos, k):
        """Horizontal distance from the PB/WR route within section k."""
        c = self.pb_cut
        if c is None or k + 1 >= len(c):
            return 0.0
        seg = self.pb_dense[c[k]:c[k + 1] + 1]
        return float(np.min(np.hypot(seg[:, 0] - pos[0], seg[:, 2] - pos[2])))

    def _section_done(self, k, tick):
        """The car just completed section k (checkpoint k -> k+1)."""
        if (self.seg0 is not None and self.sec_mode and k < len(self.sec_mode) and self.sec_mode[k] == "ai"
                and self._wr_max < self.NEAR_LINE):           # drove the whole section on the PB/WR route
            self.sec_wr.append(k)
        self._wr_max = 0.0
        if self.seg0 is not None and self.run_dir is not None and self.role == "training" and not self.branched:
            try:
                self._offer_segment(k, np.asarray(self.hist[self.seg0:], dtype=np.float64))
            except Exception:                                  # file trouble must never stop training
                pass
        self.seg0 = len(self.hist) - 1

    def _offer_segment(self, k, seg):
        """Keep the fastest drive through each section (any lap, also unfinished ones): fallback target route."""
        if len(seg) < 3:
            return
        f = self.run_dir / f"sec_best_{k}.npy"
        dur = seg[-1, 3] - seg[0, 3]
        try:
            old = np.load(f)
            if old[-1, 3] - old[0, 3] <= dur:
                return
        except (OSError, ValueError, IndexError):
            pass
        save_npy(f, seg)

    FINE_S, GAIN_P = 0.5, 0.5       # IQN: spacing of the PB's start points when snapshots are free; share of _gain_starts picks

    def _gain_starts(self):
        """Per start point, where the PB gets faster than the champion: how much more time the champion loses in the 100 m
        after the next PB point than in the 100 m after this one. The cause of lost time, not where it adds up. Super Reactors: 240 -> 734 km/h in
        0.8 s with all wheels off the road; in 3,485 laps the AI never found it. None = no PB, no champion or no gain."""
        if not self.iqn or self.iqn2 or self.pbprof is None or self.cprof is None:
            return None
        ks = sorted((k for k, st in enumerate(self.starts) if st.get("pb") and st.get("on", True)), key=lambda k: self.starts[k]["s"])
        if len(ks) < 2:
            return None
        end = min(self.pbprof[0][-1], self.cprof[0][-1])
        s = np.array([self.starts[k]["s"] for k in ks] + [end])
        pb, ch = (np.interp(np.minimum(s + 100, end), *p) - np.interp(s, *p) for p in (self.pbprof, self.cprof))
        w = np.zeros(len(self.starts))
        gain = np.maximum(np.diff(ch - pb), 0.0)
        w[ks] = gain + 0.5 * np.append(0.0, gain[:-1])      # + the next point: there the gain has begun, an easy success to learn from
        return w / w.sum() if w.sum() > 0 else None

    def _pick_start(self):
        """GAIN_P of the picks go where the PB gains speed on the champion (_gain_starts, started without shake: it would
        throw away what the PB's state is there for). Of the others, start_focus (0.5) go where laps fail (fails) or lose
        time to the ghost (tloss), half each when both are known; the rest uniform, so every start keeps some chance."""
        self._start_positions()
        n, f = len(self.starts), self.start_focus
        gain = self._gain_starts()
        self.gained = gain is not None and self.np_random.random() < self.GAIN_P
        if self.gained:
            return int(self.np_random.choice(n, p=gain))
        if len(self.tloss) != n:
            self.tloss = np.zeros(n)
        parts = [w / w.sum() for w in (self.fails, self.tloss) if len(w) == n and w.sum() > 0]
        focus = np.mean(parts, axis=0) if parts else np.full(n, 1.0 / n)
        rate = self._start_rates()
        if rate is not None and rate.sum() > 0:     # half of the focus goes to the sections that keep failing
            focus = 0.5 * focus + 0.5 * rate / rate.sum()
        even = np.array([not st.get("fine") for st in self.starts], np.float64)
        p = (1.0 - f) * even / even.sum() + f * focus
        on = np.array([st.get("on", True) for st in self.starts])
        p = p * on if on.any() else p
        i = int(self.np_random.choice(n, p=p / p.sum()))
        self.fails *= 0.995
        self.tloss *= 0.995
        return i

    @property
    def no_slide(self):
        """This lap starts at the PB's state to make something of its speed (gain or pace practice): a slide try (iqn.Slides)
        throws that away, 0 of 118 pace laps passed with one, 22 % without. Before a wall the tries stay."""
        return self.gained or self.cur_lap is not None and self.cur["cp"] >= Curriculum.BIG

    def _start_positions(self):
        """Start points' track position in m (blame, curriculum) + whether they are on the line, once per line. The PB and
        the champion can take different roads: a start off the line is paid nothing and ends after 4 s "no progress"."""
        if self.starts and self._starts_line != self._line_m:
            for st in self.starts:
                st["s"] = self._global_progress(st["pos"], st["taken"])
                st["on"] = not self.on_line_only or float(np.hypot(self.off_line, self.off_dy)) <= self.NEAR_LINE
            self._starts_line = self._line_m

    def _read_cur(self):
        """curriculum.json (Curriculum, main process): wall checkpoint + latest start allowed."""
        if self.cur_p <= 0 or not self.run_dir:
            return
        f = self.run_dir / "curriculum.json"
        try:
            m = os.path.getmtime(f)
        except OSError:
            self.cur, self._cur_m = None, None
            return
        if m != self._cur_m:
            d = read_json(f)
            self._cur_m = m
            self.cur = d if d.get("cp") is not None else None

    def _cur_pick(self):
        """The last start point before the wall checkpoint that is not past the curriculum spot (None = spawn)."""
        self._start_positions()
        c, lim = int(self.cur["cp"]), self.cur.get("s")
        best = None
        for i, st in enumerate(self.starts):
            ss = st.get("s", 0.0)
            if not st.get("on", True) or st.get("fine") or c >= Curriculum.BIG and not st.get("pb"):
                continue                            # pace practice: only the PB's own states
            if int(st["taken"]) < c and (lim is None or ss <= lim) and (best is None or ss > self.starts[best].get("s", 0.0)):
                best = i
        return best

    def _start_rates(self):
        """Per start point: (failure rate)^2 of the worst section between it and the next start point (sections.json,
        shared by all cars). caelid_3: the hard spot right after CP9 failed 99 % of laps, but its start point (2.8 s
        before CP9) only got its share through the per-car blame counts, diluted by the time-loss part."""
        r, n = self.sec_rate, len(self.starts)
        if not r or not n:
            return None
        order = sorted(range(n), key=lambda i: (self.starts[i].get("s", 0.0), self.starts[i]["taken"]))
        w = np.zeros(n)
        for a, i in enumerate(order):
            k0 = int(self.starts[i]["taken"])
            k1 = int(self.starts[order[a + 1]]["taken"]) if a + 1 < n else len(r) - 1
            ks = range(max(0, k0), min(len(r) - 1, max(k0, k1)) + 1)
            w[i] = max((float(r[k]) for k in ks), default=0.0) ** 2
        return w

    def _track_loss(self, s, phi):
        """Time lost to the ghost between consecutive start points (per start point, smoothed): where to start more."""
        ss = np.array([st.get("s", np.nan) for st in self.starts], dtype=np.float64)
        if len(self.tloss) != len(ss):
            self.tloss = np.zeros(len(ss))
        ok = np.where(ss <= s, ss, -np.inf)
        k = int(np.argmax(ok)) if np.isfinite(ok).any() else -1
        if k == self._seg_k:
            return
        if self._seg_k is not None and self._seg_k >= 0 and k >= 0 and ss[k] > ss[self._seg_k]:
            lost = max(0.0, self._seg_phi - phi)                  # seconds lost to the ghost in that stretch
            self.tloss[self._seg_k] = 0.8 * self.tloss[self._seg_k] + 0.2 * min(lost, 5.0)
        self._seg_k, self._seg_phi = k, phi

    ROLL, ROLL_TICKS = 6, 150      # retry: the newest 6 snapshots of a lap, one per 1.5 s

    def _roll_push(self, t, pos, taken, tick):
        if len(self.roll) >= self.ROLL:
            self.g.discard(self.roll.pop(0)["snap"])
        self.roll.append({"snap": self.g.snapshot(), "taken": taken, "speed": float(t.vehicle.speed), "pa": self.pa.copy(),
                          "pos": pos, "s": float(self._s), "tick": tick, **({"recall": list(self._rdq)} if self.recall_on else {})})

    def _roll_end(self, crashed):
        """Lap over. After a crash one of the car's own states 1.5-4.5 s before the last metre it won becomes a start point for
        the next lap: that is where it fails, at the speed it really brings (the PB's start points are often much faster)."""
        ok = [st for st in self.roll if 150 <= self.top[1] - st["tick"] <= 450] if crashed else []
        new = ok[int(self.np_random.integers(len(ok)))] if ok else None
        old = [st["snap"] for st in [*self.roll, *([self.back] if self.back else [])] if st is not new]
        self.roll, self.back = [], new
        if old:
            self.g.discard(*old)

    def _start_before(self, s):
        """The start point right before s, None = none. (Not sorted: the champion's points, then the PB's.)"""
        ss = np.array([st.get("s", 0.0) for st in self.starts])
        j = int(np.argmax(np.where(ss <= s, ss, -np.inf)))
        return j if ss[j] <= s else None

    def _blame(self, s, failed):
        """Credit a failed lap to the start point just before where it ended."""
        if not len(self.starts):
            return
        if self.start_i is not None and not failed:
            self.fails[self.start_i] *= 0.7
            return
        if failed:
            j = self._start_before(s)
            if j is not None:
                self.fails[j] = min(self.fails[j] + 1.0, 30.0)

    # --- plumbing --------------------------------------------------------------------------
    def _connect(self):
        old = getattr(self, "g", None)
        try:
            if old is not None:
                old.close()
        except Exception:
            pass
        self.roll, self.back = [], None                  # snapshots of the old gym
        self.g = self.session.connect(self.groups, self.lidar if self.lidar_every == 1 else None, timeout=20)
        self._scan = None
        if self.depth and not hasattr(self.g, "render"):
            raise RuntimeError("The depth picture (depth_view) needs tickgym 1.2 or newer: run "
                               "'python -m pip install -U tickgym' (or turn depth_view off).")

    def _read_depth(self):
        """The depth picture at the car's current pose (one extra TICK round trip). A refused render (GymError) gives
        an empty picture once logged; connection errors end the lap like a step's."""
        import tickgym
        if not hasattr(self, "_depth_rot"):
            self._depth_rot = tickgym.look_rotation(DEPTH_LOOK)
        try:
            r = self.g.render(DEPTH_W, DEPTH_H, fov_degrees=DEPTH_FOV, radius_m=DEPTH_R, position=DEPTH_POS,
                              rotation=self._depth_rot, frame=tickgym.RayFrame.CAR,
                              outputs=tickgym.RenderOutput.DISTANCE)
            d = np.asarray(r.distance, dtype=np.float32).reshape(-1)
            d = np.where(np.isfinite(d), np.clip(d, 0.0, DEPTH_R), DEPTH_R)
            self._depth = (1.0 - np.log1p(d) / np.log1p(DEPTH_R)).astype(np.float32)
        except getattr(tickgym, "GymError", ()) as e:
            self._depth = np.zeros(N_DEPTH, np.float32)
            if not self._depth_warned:
                self._depth_warned = True
                say(f"[{self.role}] depth picture refused by TICK ({str(e)[:100]}); feeding an empty picture")

    def _read_lidar(self, t, fresh=False):
        """(hit, distance) of the lidar rays: from the step's own scan, or with lidar_every > 1 from a separate
        raycast every N steps (reused in between)."""
        if self.lidar_every == 1:
            sc = t.lidar
        else:
            if fresh or self._scan is None or self._scan_n % self.lidar_every == 0:
                self._scan = self.g.raycast(self.lidar.rays)
            self._scan_n += 1
            sc = self._scan
        hit = np.asarray(sc.hit, dtype=bool)
        self._lid = (hit, np.where(hit, np.asarray(sc.distance, dtype=np.float32), self.ray_range))
        mat = getattr(sc, "material_id", None)
        self._lid_mat = np.asarray(mat, dtype=np.int64) if mat is not None else np.zeros(len(hit), np.int64)
        if self.depth:
            self._read_depth()
        return self._lid

    def _read_weights(self):
        """Pick up weights saved from the dashboard (applies from the next lap on); runs with frozen weights
        (rewards.json) keep theirs."""
        d = run_rewards(self.run_dir) or read_json(cfgmod.CONFIG_PATH)
        for k in cfgmod.ALL_TERMS:
            try:
                self.W[k] = float(d[k])
            except (KeyError, TypeError, ValueError):
                pass
        for k, a in (("cut_behind_s", "cut_behind"), ("ghost_window_s", "ghost_window")):
            try:
                setattr(self, a, float(d[k]))
            except (KeyError, TypeError, ValueError):
                pass

    def _read_best(self):
        self.champ_ms = read_json(self.run_dir / "best.json").get("champion_ms") if self.run_dir else None

    def _load_line(self):
        if not self.run_dir:
            return
        f = self.run_dir / "centerline.npy"
        try:
            m = os.path.getmtime(f)
            if m == self._line_m:
                return
            pts = np.load(f).astype(np.float64)
        except (OSError, ValueError):
            return
        if len(pts) < 3:
            return
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        self.dense, self._line_m = (pts, seg, np.concatenate([[0.0], np.cumsum(seg)])), m
        self.cp_arc = self._map_checkpoints()

    def _map_checkpoints(self):
        """Arc length of every checkpoint (and the finish) on the reference line, in driving order.
        Used as anchors: progress stays between the last taken and the next checkpoint. None = unreliable."""
        if self.dense is None or self.multilap:
            return None
        pts, _, cum = self.dense
        pb = None
        if self.run_dir is not None and (self.run_dir / "pb_trace.npy").exists():
            try:
                pb = np.load(self.run_dir / "pb_trace.npy")
            except (OSError, ValueError):
                pb = None
        if pb is not None and len(pb) > 2:         # exact: where your PB's checkpoint counter went up
            cut = [i for i in range(1, len(pb)) if pb[i, 4] > pb[i - 1, 4]]
            arcs = []
            for i in cut:
                d = np.linalg.norm(pts - pb[i, :3], axis=1)
                j = int(np.argmin(d))
                if d[j] > 60.0:
                    arcs = None
                    break
                arcs.append(float(cum[j]))
            if arcs:
                return np.sort(np.array(arcs))
        arcs = []
        for c in self.route[1:]:
            d = np.linalg.norm(pts - c, axis=1)
            j = int(np.argmin(d))
            if d[j] > 60.0:                      # line misses a checkpoint: no anchors
                return None
            arcs.append(float(cum[j]))
        return np.sort(np.array(arcs))

    def _load_profile(self):
        """The ghost: when the fastest run so far was at each point of the reference line."""
        if not self.run_dir or self.dense is None:
            return
        f = self.run_dir / "profile.npy"
        try:
            m = os.path.getmtime(f)
            if m == self._prof_m:
                return
            prof = np.load(f).astype(np.float64)
        except (OSError, ValueError):
            return
        if len(prof) >= 5:
            ps, pt = prof[:, 0], prof[:, 1]
            gs = np.gradient(ps) / np.maximum(np.gradient(pt / 100.0), 1e-3)       # ghost speed along the line, m/s
            gs = np.convolve(np.pad(gs, 4, mode="edge"), np.ones(9) / 9, mode="valid")
            self.prof, self.gspd, self._prof_m = (ps, pt), np.clip(gs, 0.0, 200.0), m
            self._make_vcps()

    def _load_champ(self):
        """The champion's pace on the current line: laps are cut when far behind it (not the fastest ghost)."""
        if not self.run_dir or self.dense is None:
            return
        f = self.run_dir / "champ_trace.npy"
        try:
            key = (os.path.getmtime(f), self._line_m)
        except OSError:
            return
        if key == self._cprof_key:
            return
        try:
            pr = trace_to_profile(self.dense, np.load(f))
            self.cprof, self._cprof_key = (pr[:, 0], pr[:, 1]), key
        except (OSError, ValueError, IndexError):
            pass

    def _load_pbprof(self):
        """Your PB's pace on the current line (runs with a PB only). Start points are judged by it, not by the
        champion: where the champion is slow vs the PB, practice starts there."""
        if not self.has_pb or self.dense is None:
            return
        f = self.run_dir / "pb_trace.npy"
        try:
            key = (os.path.getmtime(f), self._line_m)
        except OSError:
            return
        if key == self._pbprof_key:
            return
        try:
            pr = trace_to_profile(self.dense, np.load(f))
            self.pbprof, self._pbprof_key = (pr[:, 0], pr[:, 1]), key
        except (OSError, ValueError, IndexError):
            pass

    def _loss_phi(self, s, tick, phi):
        """The pace start points are judged by: seconds ahead of the PB when the run has one, else the ghost (phi). When
        the run mostly has to join its best sections (adapt.json join), more and more the champion's own pace: spots
        it can already drive fast but loses time at in many laps (Sapphire_A: the climb before CP2)."""
        if self.pbprof is None:
            return phi
        a = float((np.interp(s, self.pbprof[0], self.pbprof[1]) - tick) / 100.0)
        if self.join <= 0 or self.cprof is None:
            return a
        return (1.0 - self.join) * a + self.join * float((np.interp(s, self.cprof[0], self.cprof[1]) - tick) / 100.0)

    def _make_vcps(self):
        """Virtual checkpoints every few seconds of the ghost's (your PB's) pace: where it was at 4 s, 8 s, ..."""
        self.vcp_s, self.vcp_t = np.zeros(0), np.zeros(0)
        if self.prof is None or self.vcp_every <= 0:
            return
        ps, pt = self.prof
        step = self.vcp_every * 100.0
        ts = np.arange(step, pt[-1] - step * 0.5, step)
        if len(ts):
            self.vcp_s, self.vcp_t = np.interp(ts, pt, ps), ts

    def _phi(self, s, tick):
        """Seconds ahead of the ghost (negative = behind)."""
        if self.prof is None:
            return 0.0
        return float((np.interp(s, self.prof[0], self.prof[1]) - tick) / 100.0)

    def _finished(self, ms):
        """Called on every finished lap: keep the fastest run ever (best_run.txt). The ghost is NOT touched here: it
        follows the champion only (champion_ghost), so the reward target doesn't move on every lucky lap."""
        try:
            self._offer_best(ms)
        except Exception:                         # file trouble must never stop training
            pass

    def _offer_best(self, ms):
        if self.run_dir is None:
            return
        f = self.run_dir / "best_run.json"
        cur = read_json(f).get("ms")
        if cur is not None and ms >= cur:
            return
        rec = self.g.export()
        ms = int(rec.finish_ms)
        if cur is not None and ms >= cur:
            return
        tmp = self.run_dir / f"best_run.{os.getpid()}.tmp"
        InputText.write(str(tmp), rec.actions)
        replace_file(tmp, self.run_dir / "best_run.txt")
        write_json(f, {"ms": ms, "source": self.role, "t": time.time()})
        save_npy(self.run_dir / "best_trace.npy", np.asarray(self.hist, dtype=np.float64))

    def _offer_profile(self, ms):
        if self.run_dir is None or self.dense is None:
            return
        f = self.run_dir / "profile.json"
        cur = read_json(f).get("ms")
        if cur is not None and ms >= cur:
            return
        if self.guide:                            # the guide builds the ghost (PB / best sections)
            return
        prof = trace_to_profile(self.dense, np.asarray(self.hist, dtype=np.float64))
        if len(prof) < 5:
            return
        save_npy(self.run_dir / "profile.npy", prof)
        write_json(f, {"ms": ms})

    def _hit_penalty(self, w, tf, hit, speed_loss):
        return RW.hit_penalty(self, w, tf, hit, speed_loss)

    def _read_ramp(self):
        if not self.run_dir:
            return
        f = self.run_dir / "hit_ramp.json"
        try:
            m = os.path.getmtime(f)
        except OSError:
            self.hit_factor = 1.0
            return
        if m != self._ramp_m:
            self._ramp_m = m
            self.hit_factor = float(read_json(f).get("factor", 1.0))

    def _limit_ticks(self):
        """Once a champion exists, cut hopeless laps at 1.6x its time: much faster training."""
        if self.shorten and self.champ_ms:
            return min(self.max_ticks, int(self.champ_ms / 10 * 1.6) + 300)
        return self.max_ticks

    def _progress(self, pos, taken):
        """Metres driven along the route (reference line if there is one)."""
        if self.dense is not None:
            pts, seg, cum = self.dense
            s, j = line_progress(pts, seg, cum, pos, self.di)
            lo, hi = 0.0, float(cum[-1])
            if self.cp_arc is not None:           # stay inside the current checkpoint section
                n = len(self.cp_arc)
                lo = float(self.cp_arc[taken - 1]) - 20.0 if 0 < taken <= n else (0.0 if taken <= 0 else hi)
                hi = float(self.cp_arc[taken]) + 5.0 if taken < n else hi
            off = float(np.hypot(*(pos - pts[j])[[0, 2]]))
            if off > self.NEAR_LINE:              # off the line: re-acquire it anywhere in this section
                i0 = int(np.searchsorted(cum, max(lo, 0.0)))
                i1 = int(np.searchsorted(cum, hi, side="right"))
                if i1 > i0:
                    dd = np.hypot(pts[i0:i1, 0] - pos[0], pts[i0:i1, 2] - pos[2])
                    k = int(np.argmin(dd))
                    if dd[k] < self.NEAR_LINE:
                        s, j = line_progress(pts, seg, cum, pos, i0 + k + 10)
                        off = float(dd[k])
            s = float(np.clip(s, max(lo, 0.0), hi))
            self.di = min(j, int(np.searchsorted(cum, s)) + 1)
            self.off_line = off
            self.off_dy_s = float(pos[1] - pts[j][1])     # height difference to the matched line point (< 0 = below)
            self.off_dy = abs(self.off_dy_s)
            return s
        self.off_line = self.off_dy = self.off_dy_s = 0.0
        if self.multilap:
            laps, i = divmod(taken, self.n_seg)
        else:
            laps, i = 0, min(taken, self.n_seg - 1)
        proj = float(np.clip(np.dot(pos - self.route[i], self.seg_dir[i]), 0.0, self.seg_len[i]))
        return laps * self.lap_len + self.cum[i] + proj

    def _route_point(self, arc):
        if self.dense is not None:
            pts, _, cum = self.dense
            arc = min(max(arc, 0.0), cum[-1])
            return np.array([np.interp(arc, cum, pts[:, k]) for k in range(3)])
        arc = arc % self.lap_len if self.multilap else min(arc, self.lap_len)
        return np.array([np.interp(arc, self.cum, self.route[:, k]) for k in range(3)])

    def _route_points(self, arcs):
        """_route_point for many arc lengths at once: [N] -> [N, 3]."""
        arcs = np.asarray(arcs, dtype=np.float64)
        if self.dense is not None:
            pts, _, cum = self.dense
            a = np.minimum(np.maximum(arcs, 0.0), cum[-1])
            return np.stack([np.interp(a, cum, pts[:, k]) for k in range(3)], 1)
        a = arcs % self.lap_len if self.multilap else np.minimum(arcs, self.lap_len)
        return np.stack([np.interp(a, self.cum, self.route[:, k]) for k in range(3)], 1)

    def _behind_champ(self, s, tick, phi):
        if self.cprof is not None:                       # only the AI's own champion; no champion yet = no cut
            return float((np.interp(s, self.cprof[0], self.cprof[1]) - tick) / 100.0)
        return 0.0

    def _pointless_release(self, t, pos, s, speed):
        return RW.pointless_release(self, t, pos, s, speed)

    def _privileged(self, s):
        """Value-net-only inputs (the actor sees 0): ghost / PB time left, metres to the next checkpoint and to the
        finish, gap to the ghost, failure rate of this section."""
        tick = float(getattr(self, "_tick", 0))
        length = self.dense[2][-1] if self.dense is not None else self.lap_len
        g_left = 0.0
        if self.prof is not None:
            g_left = (self.prof[1][-1] - float(np.interp(s, self.prof[0], self.prof[1]))) / 100.0 / 60.0
        pb_left = (self.pb_ms / 1000.0 - tick / 100.0) / 60.0 if self.pb_ms else 0.0
        d_cp = 0.0
        if self.cp_arc is not None and 0 <= self.taken < len(self.cp_arc):
            d_cp = (float(self.cp_arc[self.taken]) - s) / 500.0
        return [float(np.clip(g_left, -5, 5)), float(np.clip(pb_left, -5, 5)), float(np.clip(d_cp, -2, 5)),
                float(np.clip((length - s) / 1000.0, -1, 10)), float(np.clip(self.phi / 5.0, -2, 2)), self._difficulty()]

    def _surface(self, t):
        """Surface inputs: per wheel material + gameplay surface (one-hot over the shared vocabulary), material of
        the road ahead seen by the downward / centre lidar rays, and the ice state. Gameplay + ice need RUNTIME
        (extra observations); without them those parts are 0."""
        rt = getattr(t, "runtime", None)
        wheels, ahead = self._materials(t, "material")
        out = [wheels]
        if self.extra and rt is not None:
            gp = [int(_f(rt, f"{k}_surface_gameplay_id")) for k in self.WHEELS4]
            out.append(onehot_ids("gameplay", gp))
        else:
            out.append(np.zeros(4 * (N_SURF + 1), np.float32))
        out.append(ahead)
        if self.extra and rt is not None:
            ice = [float(np.clip(_f(rt, f"{k}_icing_state"), -5, 5)) for k in self.WHEELS4]
            ice += [float(np.clip(_f(rt, f"{k}_icing_blend"), -5, 5)) for k in self.WHEELS4]
            ice += [_f(rt, "front_wheels_icing_grip_scale", 1.0) - 1.0, _f(rt, "rear_wheels_icing_grip_scale", 1.0) - 1.0,
                    float(_f(rt, "is_any_wheel_on_ice_or_snow") > 0.5)]
            out.append(np.clip(np.asarray(ice, np.float32), -5, 5))
        else:
            out.append(np.zeros(self.N_ICE, np.float32))
        return np.concatenate(out)

    def _materials(self, t, kind):
        """Material one-hots of the 4 wheels and of the SURF_RAYS ahead (zero rows: no hit / ray missing)."""
        mats = getattr(t.wheels, "material_id", None)
        wheels = onehot_ids(kind, mats) if mats is not None else np.zeros(4 * (N_SURF + 1), np.float32)
        hit = self._lid[0]
        rays = [i for i in self.SURF_RAYS if i < len(hit)]
        ahead = onehot_ids(kind, self._lid_mat[rays], hit[rays])
        ahead = np.concatenate([ahead, np.zeros(len(self.SURF_RAYS) * (N_SURF + 1) - len(ahead), np.float32)])
        return wheels, ahead

    def _extras(self, t, q, pos, s):
        """41 extra features (see EXTRA_NAMES). All zero when extra observations are switched off."""
        n = len(EXTRA_NAMES)
        if not self.extra:
            return [0.0] * n
        v, w, rt, ef = t.vehicle, t.wheels, t.runtime, t.effects
        lv = to_car_frame(q, v.linear_velocity)
        acc = np.zeros(3) if self._prev_lv is None else (lv - self._prev_lv) / (self.ticks * 0.01)
        self._prev_lv = lv
        out = list(np.clip(acc / 20.0, -5.0, 5.0))                                       # acceleration (collisions, traction)
        out += list(np.asarray(w.angular_velocity, dtype=np.float32) / 300.0)             # wheel spin
        out += [0.0]          # old "icing" slot: kept 0 (trained checkpoints expect it); real ice inputs: _surface()
        hit = _f(rt, "wall_hit_this_step")
        out += [_f(rt, "forward_motion_alignment_scale", 1.0), hit, _f(rt, "roof_contact_this_step"),
                _f(rt, "wetness"), _f(rt, "surface_grip_scale", 1.0), _f(rt, "soft_surface_wheel_count") / 4.0,
                0.0, _f(v, "in_water")]     # old "on_ice" slot: kept 0, see _surface()
        out += [_f(rt, "accel_coef", 1.0) - 1.0, _f(rt, "control_coef", 1.0) - 1.0,
                _f(rt, "gravity_coef", 1.0) - 1.0, _f(rt, "adherence_coef", 1.0) - 1.0]
        rdir = _f(ef, "reactor_direction")
        out += [_f(ef, "turbo") / 5.0, min(_f(ef, "turbo_remaining_ms") / 6000.0, 1.0), _f(ef, "reactor") / 2.0,
                float(rdir == 1) - float(rdir == 2), float(_f(ef, "engine") == 1), _f(ef, "no_brakes"),
                _f(ef, "no_steering"), _f(ef, "no_grip"), _f(ef, "fragile"), _f(ef, "slow_motion", 1.0) - 1.0,
                _f(ef, "cruise_speed") / 100.0]
        if self.ghost_in and self.prof is not None and self.gspd is not None:            # the ghost's pace here and ahead
            ps = self.prof[0]
            g0, g1, g2 = (float(np.interp(s + d, ps, self.gspd)) for d in (0.0, 25.0, 60.0))
            out += [float(np.clip(self.phi / 5.0, -2.0, 2.0)), g0 / 100.0, g1 / 100.0, g2 / 100.0,
                    float(np.clip((float(v.speed) - g0) / 50.0, -2.0, 2.0))]
        else:
            out += [0.0] * 5
        length = self.dense[2][-1] if self.dense is not None else self.lap_len
        cp, ahead = self._route_points([s, s + 5.0])
        off, tan = to_car_frame(q, cp - pos), to_car_frame(q, ahead - cp)
        # one AI for many maps (IQN): not how far into the lap it is, or it could learn each route by heart with it
        out += [0.0 if self.iqn and self.slug else min(s / max(length, 1.0), 2.0), float(np.clip(off[0] / 10.0, -3.0, 3.0)),
                float(np.arctan2(tan[0], tan[2]) / np.pi)]
        self.since_hit = 0 if hit else min(self.since_hit + 1, 20)
        self.air = 0 if np.any(np.asarray(w.contact, dtype=bool)) else min(self.air + 1, 20)
        out += [1.0 - self.since_hit / 20.0, self.air / 20.0]
        return out

    def _grip_block(self, t):
        """N_GRIP floats from TICK 3.6's runtime fields (0 without them)."""
        rt = getattr(t, "runtime", None) if self.extra else None
        if rt is None:
            return [0.0] * N_GRIP
        return [float(np.clip(_f(rt, "slip_excess_ratio"), 0.0, 5.0)),
                float(np.clip(_f(rt, "soft_surface_peak_wheel_count") / 4.0, 0.0, 1.0)),
                _tick_age(_f(rt, "brake_malus_start_tick_age", -1.0)),
                _tick_age(_f(rt, "brake_malus_end_tick_age", -1.0))]

    def _recall_sample(self, t, steer):
        """One recall sample: sideways speed, yaw rate (car frame), steer sent (-1..1), speed."""
        v = t.vehicle
        lv, av = to_car_frame(v.rotation, v.linear_velocity), to_car_frame(v.rotation, v.angular_velocity)
        return [float(np.clip(lv[0] / 30.0, -3, 3)), float(np.clip(av[1] / 5.0, -3, 3)), float(steer),
                float(v.speed) / 100.0]

    def _recall_push(self, t, steer):
        if self.recall_on:
            self._rdq.append(self._recall_sample(t, steer))

    def _recall_fill(self, t, steer=0.0):
        """Whole recall history = the state at t (spawn / restored start point with no history saved)."""
        self._rdq = deque([self._recall_sample(t, steer)] * self._rdq.maxlen, maxlen=self._rdq.maxlen)

    def _recall_block(self):
        """16 floats, oldest first: 2.0 s, 1.5 s, 1.0 s, 0.5 s ago (clamped to the oldest sample)."""
        dq, out = self._rdq, []
        for k in (4, 3, 2, 1):
            out += dq[max(-len(dq), -1 - k * self._rlag)]
        return out

    def _obs(self, t, s):
        self._last_t = t
        v, w, d = t.vehicle, t.wheels, t.drivetrain
        q, pos = v.rotation, np.asarray(v.position, dtype=np.float64)
        f = [v.speed / 100.0]
        f += list(to_car_frame(q, v.linear_velocity) / 100.0)
        f += list(to_car_frame(q, v.angular_velocity) / 10.0)
        f += list(to_car_frame(q, [0.0, 1.0, 0.0]))                 # world "up" in the car frame (roll/pitch)
        f += list(np.asarray(w.contact, dtype=np.float32))
        f += list(np.asarray(w.slipping, dtype=np.float32))
        f += [d.steer / 127.0, d.gear / 5.0]
        f += list(self.pa)                                          # last two actions (input latency)
        nl, npv = len(self.LOOK), len(self.PREVIEW)                 # all route points of this step in one go
        locs = to_car_frame_many(q, self._route_points(s + self._ARCS) - pos)
        for loc in locs[:nl]:                                       # where the route goes next
            n = float(np.linalg.norm(loc)) + 1e-6
            f += [float(np.arctan2(loc[0], loc[2]) / np.pi), float(loc[1] / n)]
        f += self._extras(t, q, pos, s)
        for loc in locs[nl:nl + npv]:                               # track memory: line ahead, far beyond the lidar
            n = float(np.linalg.norm(loc)) + 1e-6
            f += [float(np.arctan2(loc[0], loc[2]) / np.pi), float(loc[1] / n)]
        lv, av = to_car_frame(q, v.linear_velocity), to_car_frame(q, v.angular_velocity)
        self.mem = self.mem[1:] + [[float(np.clip(lv[0] / 30.0, -3, 3)), float(np.clip(av[1] / 5.0, -3, 3)),
                                    float(v.speed) / 100.0]]
        f += [x for row in self.mem for x in row]                    # oldest first
        f += list(np.clip(locs[nl + npv:] / 100.0, -5.0, 5.0).ravel())   # the line ahead in 3D, up to 400 m
        f += list(self.pa_old)
        f.append(self._difficulty())                                 # section failure rate (exploration focus)
        f += list(self._surface(t))                                  # what the wheels are on, what is ahead, ice
        if self.recall_on:
            f += self._recall_block()                                    # what the car did 0.5..2 s ago
        if self.surf2:
            f += list(np.concatenate(self._materials(t, "material2")))   # surfaces beyond the 16 first-page slots
        if self.grip:
            f += self._grip_block(t)                                 # sliding past grip, soft ground, brake malus
        if self.depth:
            f += list(self._depth)                                   # depth picture ahead (end of the non-lidar block)
        hit, dist = self._lid
        f += list(np.minimum(dist, self.ray_range) / self.ray_range)
        if self.cam_n:                                               # camera surfaces: vocab slot, 0 = no hit
            c0 = len(hit) - self.cam_n
            ch, cm = hit[c0:], self._lid_mat[c0:]
            f += self._cam_surf(ch, cm)
        if self.priv:
            f += self._privileged(s)
        self._last_obs = np.clip(np.nan_to_num(np.asarray(f, dtype=np.float32)), -10, 10)
        return self._last_obs

    # --- gym API ---------------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._branch_drop()
        self.branched = False
        if self.has_pb:                          # own line switched on / off by the tester (own_line.json)
            self.own = own_on(self.run_dir)
            self.guide = not self.own
        self._read_weights()
        self._read_best()
        self._load_line()
        self._load_profile()
        self._load_champ()
        self._load_pbprof()
        try:
            self._build_starts()                # replays runs to take snapshots: must happen BEFORE the reset
        except (TransportError, TimeoutError, ConnectionError):
            self._connect()
        try:
            t = self.g.reset(seed=0)            # physics is deterministic
        except TransportError:
            self._connect()
            t = self.g.reset(seed=0)
        self.taken, self.slow, self.prev_speed, self.di = 0, 0, 0.0, 0
        self._prev_lv, self.since_hit, self.air = None, 20, 0
        self.pa = np.zeros(8)
        if self.recall_on:
            self._recall_fill(t)
        self.mem = [[0.0, 0.0, 0.0]] * self.N_HIST
        self.pa_old = np.zeros(12)
        self.shake_n = 0
        self.sbuf, self.pbuf, self.nbuf, self.far, self.stall = [], [], [], 0, 0
        self.fall = 0
        self.np_n = max(2, self.NP_TICKS // self.ticks)       # steps in the no-progress window (4 s)
        self.limit = self._limit_ticks()
        if self.pnorm > 0:                     # every map's full lap pays like a pnorm-metre lap (clipped 0.2..5 so
            length = self.dense[2][-1] if self.dense is not None else self.lap_len   # driving always beats waiting)
            self.pscale = float(np.clip(self.pnorm / max(length, 1.0), 0.2, 5.0))
        self.start_i, self.acts = None, []
        self._prefix, self._prefix_path = [], []
        self.rsum, self.rsteps = {}, 0
        self.cov_spd = {}
        self._seg_k, self._seg_phi = None, 0.0
        self.why, self.hits = "", 0
        self.ast = np.zeros(10)     # this lap: steps per throttle mode (4), sum |steer|/127, full-lock steps, speed, n, max m, slides
        self.cur_lap, self.retried, self.gained, self.top, i = None, False, False, (0.0, 0), None
        self._read_cur()
        if self.iqn and self.has_pb and self.role == "training" and self.run_dir:
            self.join = float(read_json(self.run_dir / "adapt.json").get("join", 0.0))
        if self.starts and not self.spawn_next:
            u = self.np_random.random()
            if u < self.mid_p:
                i = "back" if self.back and self.np_random.random() < self.retry_p else "pick"
            elif self.cur and u < self.mid_p + (1.0 - self.mid_p) * self.cur_p:   # would start at the spawn
                self.cur_lap = 0.0
                i = "cur"
        if i is not None:
            try:
                self.retried = i == "back"
                i = self._start_before(self.back["s"]) or 0 if self.retried else self._pick_start() if i == "pick" else self._cur_pick()
                if i is None:
                    raise _NoStart()                    # curriculum spot behind every start point
                st = self.back if self.retried else self.starts[i]
                if self.cur_lap is not None:
                    self.cur_lap = st["s"]         # before the shake, so "one point back" is really one point
                t = self.g.restore(st["snap"])
                self.start_i, self.taken, self.prev_speed, self.pa = i, st["taken"], st["speed"], st["pa"].copy()
                if self.iqn2 and st.get("n"):          # what led here: the frontier drive's first n steps
                    self._prefix = list(self._src_acts[:st["n"]])
                    self._prefix_path = list(self._src_path[:st["n"]])
                self.shake_n = 0
                if self.recall_on:              # the car's last 2 s before the start point (or the spawn's, if none)
                    if st.get("recall"):
                        self._rdq = deque(st["recall"], maxlen=self._rdq.maxlen)
                    else:
                        self._recall_fill(t, float(self.pa[0]))
                if self.jit_s > 0 and not self.gained:
                    t = self._shake(st, t)
            except _NoStart:                    # = the curriculum's last step: the spawn itself
                pass
            except Exception:                   # snapshot lost: fall back to a normal start
                self.starts, self.fails, self._ca_m, self.cur_lap, self.retried = [], np.zeros(0), None, None, False
                t = self.g.reset(seed=0)
        self._start_positions()
        if self.start_i is None and int(t.race.race_tick) > 0:     # never hand a car a half-driven lap
            t = self.g.reset(seed=0)
        pos = np.asarray(t.vehicle.position, dtype=np.float64)
        tick = int(t.race.race_tick) if self.start_i is not None else 0
        self._tick = tick
        if self.iqn2 and self.start_i is not None:     # IQN v2: a start point's lap gets the full limit from there
            self.limit = tick + self.max_ticks
        self.di = 0
        self._s = self._global_progress(pos, self.taken) if self.start_i is not None else self._progress(pos, 0)
        self.phi = self._phi(self._s, tick)
        self.cov_s0 = self.cov_max = float(self._s)
        self.start_s = self.cov_s0 if self.start_i is not None else 0.0    # m along the line where this lap started
        self.vcp_i = int(np.searchsorted(self.vcp_s, self._s, side="right"))
        self.hist = [[*pos, tick, self.taken]]
        self.s4 = [float(self._s)]              # paid progress over the last 4 s (window starts at the spawn / start point)
        self._smax, self._smax_n = float(self._s), 0
        self._dfin = float(np.linalg.norm(pos - self.route[-1]))
        self.cp0, self.sec_wr, self._wr_max = self.taken, [], 0.0
        self.seg0 = 0 if self.start_i is None else None     # section segments only from a checkpoint crossing
        self._read_sections()
        self._read_ramp()
        self._read_lidar(t, fresh=True)
        return self._obs(t, self._s), {}

    def step(self, action):
        watchdog()
        mode = int(np.clip(np.round(float(action[1])), 0, self.n_modes - 1))
        steer = steer_value(action[0], self.STEER, self.analog)
        self.acts.append((steer, mode))
        c0 = time.perf_counter()
        try:
            t = self.g.step(self.ticks, steer=steer, accelerate=mode in GAS, brake=mode in BRAKE)
            self._read_lidar(t)
            c1 = time.perf_counter()
            self.tm["tick"] += c1 - c0                           # TICK round trips (step + any raycast)
        except (TransportError, TimeoutError, ConnectionError):   # game hiccup / no answer in 20 s: new gym, end lap
            self._connect()
            info = {"finished": False, "race_ms": 0, "cp": self.taken, "tick": 0, "end": "gym lost",
                    "cp0": self.cp0, "map": self.slug, "mid": self.start_i is not None}
            return self._last_obs, 0.0, False, True, info

        W, r = self.W, {}
        pos = np.asarray(t.vehicle.position, dtype=np.float64)
        taken, tick = int(t.race.checkpoints_taken), int(t.race.race_tick)
        self._tick = tick
        s = self._progress(pos, taken)
        speed = float(t.vehicle.speed)
        dp = s - self._s                      # _s = progress already paid; a skipped stretch is paid at
        dp = self._paid_dp(dp, speed)
        # Saphire: fell off the road (sideways, then onto a road 19 m below the line) and was paid by projection
        held = self.on_line_only and float(np.hypot(self.off_line, self.off_dy)) > self.NEAR_LINE
        if held:
            dp = 0.0
        if self.fall_end_s > 0:               # Saphire: flew off the turn after the ramp onto a road 19 m below
            if not (held and self.off_dy_s < -self.NEAR_LINE):
                self.fall = 0
            elif np.any(np.asarray(t.wheels.contact, dtype=bool)):
                self.fall += self.ticks       # on the ground below the line; airborne steps (bounces) keep the count
        r, phi, kn, ck = RW.step_terms(self, r, t, pos, s, dp, speed, steer, mode, taken, tick)   # all per-step terms
        if self.starts and (self.prof is not None or self.pbprof is not None) and self.mid_p > 0 and not self.trial:
            self._track_loss(s, self._loss_phi(s, tick, phi))
        tf = self.tf
        self.prev_speed = speed
        if not held:                          # off the line: paid progress frozen both ways until it rejoins
            self._s = self._s + dp if s >= self._s else s
        self._dfin = min(self._dfin, float(np.linalg.norm(pos - self.route[-1])))
        if self.iqn2 and self._s > self._smax:
            self._smax, self._smax_n = float(self._s), len(self.acts)
        self.s4 = (self.s4 + [float(self._s)])[-(self.np_n + 1):]
        if self.extra and _f(t.runtime, "wall_hit_this_step"):
            self.hits += 1
        a = self.ast
        a[mode] += 1
        a[4] += abs(steer) / 127.0
        a[5] += abs(steer) >= 127
        a[6] += speed
        a[7] += 1
        a[8] = max(a[8], self._s)
        lv = to_car_frame(t.vehicle.rotation, t.vehicle.linear_velocity)     # sliding > 5 degrees on the wheels
        a[9] += speed > 10 and abs(lv[0]) > 0.087 * speed and np.sum(np.asarray(t.wheels.contact, dtype=bool)) >= 3
        if self.cov_on:
            self.cov_max = max(self.cov_max, self._s)
            a = self.cov_spd.setdefault(ck, [0.0, 0])
            a[0] += speed
            a[1] += 1
        self.pa_old = np.concatenate([self.pa[4:8], self.pa_old[:8]])
        self.pa = np.concatenate([[steer / 127.0], MODE_VEC[mode], self.pa[:4]])
        if self.recall_on:
            self._recall_push(t, self.pa[0])
        if self.retry_p and not self.trial and not self.branched:
            if self._s > self.top[0] + 1.0:
                self.top = (float(self._s), tick)
            if len(self.acts) * self.ticks % self.ROLL_TICKS < self.ticks and not (t.finished or held):
                self._roll_push(t, pos, taken, tick)
        prev_taken = self.hist[-1][4] if self.hist else taken
        self.hist.append([*pos, tick, taken])
        if self.sec_mode and taken < len(self.sec_mode) and self.sec_mode[taken] == "ai" and self.pb_dense is not None:
            self._wr_max = max(self._wr_max, self._pb_off(pos, taken))   # is it driving the PB/WR route here?
        if taken > prev_taken:
            self._section_done(int(prev_taken), tick)

        end, terminated, truncated = "", False, False
        length = self.dense[2][-1] if self.dense is not None else self.lap_len
        # Ending a lap early (stuck / off the track) costs what driving the rest of it would have paid,
        # so giving up is never cheaper than pushing on through a bad section.
        give_up = RW.give_up_cost(self, W, length, s)
        if t.finished:
            terminated, end = True, "finished"
            r["finish"] = RW.finish_bonus(self, W, int(t.race.race_time_ms))
            if self.start_i is None and not self.branched:   # mid-track / search laps: not saved as best run
                self._finished(int(t.race.race_time_ms))
        elif t.race.entered_off_zone:
            terminated, end = True, "off-zone"
            r["end"] = -(W["w_offzone"] + give_up)
        else:
            self.slow = self.slow + self.ticks if (speed < 1.5 and tick > 300) else 0
            nb = max(2, 200 // self.ticks)
            self.sbuf = (self.sbuf + [s])[-nb:]
            self.pbuf = (self.pbuf + [pos])[-nb:]
            self.nbuf = (self.nbuf + [self.off_line < self.NEAR_LINE])[-nb:]
            full = len(self.sbuf) >= nb and tick > 300
            moved = float(np.sum(np.linalg.norm(np.diff(np.asarray(self.pbuf), axis=0), axis=1)))
            if all(self.nbuf) and full and self.sbuf[-1] - self.sbuf[0] < 2.0:
                # on the line but not getting along it: if the car still moves (e.g. the line jumps a gap or
                # goes through a wall it can't take), give it 4 s more before calling it stuck
                self.stall = self.stall + self.ticks if moved >= 3.0 else self.STALL_TICKS
            else:
                self.stall = 0
            # IQN learns mini-races: a stall on the line / a long way off the line does NOT end its lap (that would
            # cut the mini-race short); the car keeps paying the time cost every step. Standing still is still stuck.
            stall_cut = self.stall >= self.STALL_TICKS and not self.iqn
            no_progress = full and (moved < 3.0 or stall_cut)   # distance actually driven
            # moving, but < 5 m further along the line in 4 s (lost next to the track, bouncing off walls): give up,
            # for every algorithm (caelid_3: 377 laps drove on like that for ~15 s to the lap limit after CP9). The
            # window starts at the spawn / start point, so it never fires in the first 4 s of a lap.
            lost = len(self.s4) > self.np_n and tick > 300 and self.s4[-1] - self.s4[0] < self.NP_M
            self.far = self.far + self.ticks if self.off_line > self.FAR_LINE else 0
            if self.slow >= 200 or no_progress or lost:                         # stuck
                terminated, end = True, "stuck"
                self.why = ("slow" if self.slow >= 200 else "no move" if full and moved < 3.0
                            else "stall" if no_progress else "no progress")
                r["end"] = -(W["w_stuck"] + give_up)
            elif self.fall_end_s > 0 and self.fall >= self.fall_end_s * 100:   # landed below the line: give up
                terminated, end = True, "stuck"
                self.why = "fell"
                r["end"] = -(W["w_stuck"] + give_up)
            elif self.far >= self.FAR_TICKS and not self.iqn:                  # lost, far off the line (PPO)
                terminated, end = True, "far off line"
                self.why = "far"
                r["end"] = -(W["w_stuck"] + give_up)
            elif (self.role == "training" and self.cut_behind and tick > 500
                  and self._behind_champ(s, tick, phi) < -self.cut_behind):      # tests always drive the full lap
                truncated, end = True, "behind ghost"                            # hopeless lap: save the time
            elif tick >= self.limit:
                truncated, end = True, "timeout"
                self.why = "lap limit"
        for k, v in r.items():
            if v or k in self.rsum:                  # terms whose weight is 0 never show up in the breakdown
                self.rsum[k] = self.rsum.get(k, 0.0) + v
        self.rsteps += 1
        reward = float(sum(r.values()))
        if (terminated or truncated) and not self.trial:
            self._blame(s, end not in ("finished",))
            if self.retry_p:
                self._roll_end(end not in ("finished", "timeout", "behind ghost"))
            if self.iqn2 and self.role == "training" and self.run_dir is not None:
                try:
                    self._offer_frontier()
                except Exception:                              # file trouble must never stop training
                    pass
        info = {"finished": bool(t.finished), "race_ms": int(t.race.race_time_ms),
                "cp": taken, "tick": tick, "end": end, "mid": self.start_i is not None, "cp0": self.cp0,
                "shake": self.shake_n if self.start_i is not None else 0,
                "secs_wr": list(self.sec_wr), "map": self.slug, "pool": 1 if self.pool_car else 0,
                "n_seg": int(self.n_seg), "start_s": round(self.start_s, 1), **({"retry": 1} if self.retried else {"gain": 1} if self.gained and self.start_i is not None else {}),
                **({"cur": 1, "cur_cp": int(self.cur["cp"]), "cur_s": self.cur_lap}
                   if self.cur_lap is not None and self.cur else {}),
                "x": round(float(pos[0]), 1), "z": round(float(pos[2]), 1)}
        c2 = time.perf_counter()
        obs = self._obs(t, s)
        c3 = time.perf_counter()
        self.tm["obs"] += c3 - c2
        self.tm["env"] += c2 - c1                                # rewards, progress, stuck rules
        self.tm["n"] += 1
        info["aux"] = (float(_f(t.runtime, "wall_hit_this_step") if self.extra else 0.0) or float(r["crash"] < 0),
                       float(np.any(np.asarray(t.wheels.contact, dtype=bool))), tick, taken)
        if terminated or truncated:
            info["rb"], info["rsteps"] = dict(self.rsum), self.rsteps
            if self.start_i is None:             # race ms at each checkpoint (step resolution), laps from the spawn
                at = [(a, b) for a, b in zip(self.hist, self.hist[1:]) if b[4] > a[4]
                      and not (t.finished and b[3] * 10 >= t.race.race_time_ms)]
                info["cps"] = [int(b[3]) * 10 for a, b in at]
                info["cpv"] = [round(float(np.linalg.norm(np.subtract(b[:3], a[:3]))) / max(b[3] - a[3], 1) * 360) for a, b in at]
            a, n = self.ast, max(self.ast[7], 1)
            info["ast"] = {"m": [round(float(x) / n, 3) for x in a[:self.n_modes]], "sa": round(float(a[4] / n), 3),
                           "fl": round(float(a[5] / n), 3), "sl": round(float(a[9] / n), 3), "v": round(float(a[6] / n), 1), "s": round(float(a[8]), 1),
                           # how the lap ended: stuck rule (slow < 1.5 m/s 2 s / no move < 3 m in 2 s / stall on the
                           # line), speed at the end, wall hits this lap, metres off the line
                           "why": self.why, "v_end": round(speed, 1), "hits": int(self.hits),
                           "off": round(float(self.off_line), 1), "dy": round(float(self.off_dy_s), 1),   # dy < 0 = below it
                           # metres gained along the line in the last 4 s (no-progress rule: < 5 ends the lap)
                           "dp4": round(float(self.s4[-1] - self.s4[0]), 1),
                           # closest straight-line distance to the finish this lap (line-independent: A/B)
                           "dfin": round(self._dfin, 1)}
            if self.cov_on:
                info["cov"] = self._cov_info(length, bool(t.finished))
            info["tm"], self.tm = self.tm, {"tick": 0.0, "obs": 0.0, "env": 0.0, "n": 0}
        return obs, float(reward), terminated, truncated, info

    # --- IQN v2 frontier (furthest drive so far) -----------------------------------------------------------
    FR_MIN_GAIN = 5.0          # m: a lap must beat the frontier by this much to replace it
    FR_REBUILD_S = 120.0       # s: start points from a moved frontier are rebuilt at most this often per car

    def _frontier_s(self, d):
        """The stored frontier's progress on the CURRENT line (it was measured on whatever line was in use then)."""
        if not d:
            return -1e9
        if d.get("line") != str(self._line_m) and d.get("end") is not None:
            return float(self._global_progress(np.asarray(d["end"], dtype=np.float64), int(d.get("taken", 0))))
        return float(d.get("s", -1e9))

    def _offer_frontier(self):
        """A lap that got further than any before: its actions (with the start point's prefix, so they replay from
        the start) become frontier_actions.json = the start-point source before a champion exists. Maps without a
        PB file and with fewer than 2 checkpoints also take their line from it (rebuilt when it grows >= 20 m).
        Compare-and-write under a lock: several cars may end record laps at once."""
        if self.start_i is not None and not self._prefix:     # a start point we can't replay from the start
            return
        f = self.run_dir / "frontier_actions.json"
        with file_lock(f):
            if self._smax <= self._frontier_s(read_json(f)) + self.FR_MIN_GAIN:
                return
            n = self._smax_n
            acts = [[int(a), int(b)] for a, b in self._prefix + self.acts[:n]]
            path = [list(p) for p in self._prefix_path] + [h[:3] for h in self.hist[:n + 1]]
            end, taken = [float(x) for x in self.hist[n][:3]], int(self.hist[n][4])
            rec = {"s": round(self._smax, 2), "acts": acts, "ticks": self.ticks, "line": str(self._line_m),
                   "end": end, "taken": taken, "t": time.time()}
            write_json(f, rec)
            if self.has_pb or len(self.route) - 2 >= 2 or len(path) < 3:
                return
            meta_f, line_f = self.run_dir / "centerline.json", self.run_dir / "centerline.npy"
            meta = read_json(meta_f)
            if line_f.exists() and not meta.get("frontier"):         # a line from a finish / PB: keep it
                return
            if line_f.exists() and self._smax < float(meta.get("s", 0.0)) + 20.0:
                return
            line = make_line(cut_loops(np.asarray(path, dtype=np.float64)))
            # beyond the frontier the line goes on straight through the route points still ahead to the finish, so
            # progress past the furthest point keeps paying (a line ending at the frontier would cap it there)
            fin = self.route[-1]
            d_end = float(np.linalg.norm(line[-1] - fin))
            ahead = [p for p in self.route[1:] if float(np.linalg.norm(p - fin)) < d_end - 1.0]
            if ahead:
                line = np.vstack([line] + [np.asarray(p, dtype=np.float64)[None] for p in ahead])
            save_npy(line_f, line)
            self._load_line()                                          # re-measure the frontier on the new line
            s_new = float(self._global_progress(np.asarray(end), taken))
            write_json(f, dict(rec, s=round(s_new, 2), line=str(self._line_m)))
            write_json(meta_f, {"frontier": True, "s": round(s_new, 2), "t": time.time()})

    def _cam_surf(self, hit, mat):
        """Camera surface channel: slot in the camera's own vocabulary (scenery ids never fill the wheels' slots)."""
        return [(surface_slot("camera", m) + 1) / (N_SURF + 1.0) if h else 0.0 for h, m in zip(hit, mat)]

    # --- coverage (novelty -> speed focus) ---------------------------------------------------------------
    def _known(self, s):
        """(known 0..1 or None when coverage is off, stretch index) at progress s."""
        k = int(max(s, 0.0) // self.cov_len)
        if not self.cov_on:
            return None, k
        return (float(self.cov_known[k]) if k < len(self.cov_known) else 0.0), k

    def _wks(self, k):
        """w_known scale of stretch k (< 1 where the reduced progress pay would not beat the time cost)."""
        return float(self.cov_wks[k]) if k < len(self.cov_wks) else 1.0

    def set_cov(self, d):
        self.cov_known = np.asarray(d.get("known", []), dtype=np.float64)
        self.cov_wks = np.asarray(d.get("wks", []), dtype=np.float64)

    def _cov_info(self, length, finished):
        """Stretches this lap drove through completely: [k0, k1). A lap failing inside a stretch doesn't count it."""
        L = self.cov_len
        k0 = int(np.ceil(self.cov_s0 / L - 1e-9))
        k1 = int(np.ceil(length / L)) if finished else int(self.cov_max // L)
        spd = {int(k): round(a[0] / a[1], 2) for k, a in self.cov_spd.items() if a[1] and k0 <= k < k1}
        cpa = [round(float(x), 1) for x in self.cp_arc] if self.cp_arc is not None else []
        return {"k0": k0, "k1": max(k0, k1), "spd": spd, "cp_arc": cpa, "ps": round(self.pscale, 4),
                "n": int(np.ceil(length / L))}

    # --- search: branch save / restore (car_worker's {"branch"} / {"restore"} messages) ----------------------
    def branch_save(self):
        """Snapshot the car + copy BRANCH_STATE: branch_restore() goes back here, as often as needed. The previous
        branch snapshot is discarded first (mid-starts use max-2 snapshots, so 1 branch always fits)."""
        self._branch_drop()
        snap = self.g.snapshot()
        self._branch = (snap, {k: self._branch_copy(k, getattr(self, k)) for k in BRANCH_STATE if hasattr(self, k)})
        self.branched = True
        return self._last_obs

    def branch_restore(self):
        """Back to the last branch_save(): the car and every per-lap attribute. Returns the obs at the branch."""
        snap, st = self._branch
        self.g.restore(snap)
        for k, v in st.items():
            setattr(self, k, self._branch_copy(k, v))
        return self._last_obs

    @staticmethod
    def _branch_copy(k, v):
        """hist / acts grow with the lap and their rows never change: copying only the list saves ~9 ms per search try."""
        return list(v) if k in ("hist", "acts") else copy.deepcopy(v)

    def _branch_drop(self):
        if self._branch is not None:
            try:
                self.g.discard(self._branch[0])
            except Exception:                  # gym lost / reconnected: the snapshot is gone anyway
                pass
            self._branch = None

    def _drop_snapshots(self):
        """A kept map is handed over without snapshots (only training cars take them, one car at a time per open map)."""
        if self.keep and self.role == "training":
            try:
                old = self.g.snapshots()
                if old:
                    self.g.discard(*old)
            except Exception as e:
                say(f"TICK did not drop old snapshots: {str(e)[:120]}")

    def close(self):
        self._branch_drop()
        self._drop_snapshots()
        try:
            self.g.close()
            if not self.keep:
                self.session.close()
        except Exception as e:                   # an open map keeps using TICK's memory: say so
            say(f"TICK did not close the map: {type(e).__name__}: {str(e)[:120]}")


class StuckWatch:
    """Notices when most laps end "stuck" at the same spot and says where (once every 10 minutes at most)."""

    def __init__(self, n=200):
        self.n, self.ends, self.last = n, [], 0.0
        self.t0, self.spawn, self.last_cp = time.time(), [], 0.0

    def add(self, info):
        if info.get("x") is None:
            return
        self._cp_check(info)
        self.ends = (self.ends + [(info.get("end", ""), float(info["x"]), float(info["z"]), int(info.get("cp", 0)))])[-self.n:]
        if len(self.ends) < self.n or time.time() - self.last < 600:
            return
        st = [e for e in self.ends if e[0] == "stuck"]
        if len(st) < 0.8 * self.n:
            return
        xz = np.array([[e[1], e[2]] for e in st])
        mid = np.median(xz, axis=0)
        near = np.linalg.norm(xz - mid, axis=1) < 30.0
        if near.sum() < 0.8 * self.n:
            return
        cps = [e[3] for e, k in zip(st, near) if k]
        self.last = time.time()
        say(f"Hint: {int(near.sum()) * 100 // self.n}% of the last {self.n} laps ended 'stuck' within 30 m of "
            f"x={mid[0]:.0f} z={mid[1]:.0f} (after checkpoint {max(set(cps), key=cps.count)}). Something there "
            "blocks progress (e.g. the AI's route leaves the target line).")

    def _cp_check(self, info):
        """Laps from the start line that never finish and mostly end before the same checkpoint (any end reason)."""
        if info.get("mid"):
            return
        self.spawn = (self.spawn + [(bool(info.get("finished")), int(info.get("cp", 0)), float(info["x"]), float(info["z"]))])[-self.n:]
        now = time.time()
        if len(self.spawn) < self.n or now - self.t0 < 900 or now - self.last_cp < 600 or any(e[0] for e in self.spawn):
            return
        cps = [e[1] for e in self.spawn]
        cp = max(set(cps), key=cps.count)
        k = cps.count(cp)
        if k < 0.8 * self.n:
            return
        mx, mz = np.median([[e[2], e[3]] for e in self.spawn if e[1] == cp], axis=0)
        self.last_cp = now
        say((f"{info['map']}: " if info.get("map") and not ABOUT[0] else "")
            + f"Hint: {k * 100 // self.n}% of the last {self.n} laps from the start line ended before checkpoint "
            f"{cp + 1} (median end x={mx:.0f} z={mz:.0f}). Watch one with `python tm_ai.py drive`.")


def _make_env(cfg, run_dir):
    from stable_baselines3.common.monitor import Monitor
    raise_priority()                                  # runs inside the car's own process
    return Monitor(TMEnv(cfg, run_dir))
