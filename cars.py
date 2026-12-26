"""
Cars in their own processes (CarPool + car_worker), PPO's lock-step VecEnv on it, profiling, car benchmark.
"""
import argparse
import faulthandler
import json
import os
import warnings
warnings.filterwarnings("ignore", message=r".*(get_schedule_fn|constant_fn).*")   # SB3 deprecation noise
import sys
import time
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from tickgym import Action, Client, InputText, Lidar, TelemetryGroup, TickError, TransportError

import config as cfgmod
import npq
from common import *  # noqa: F401,F403
from common import _f, _cp_cuts, _wp_kind, _vocab_load, _VOCAB, _hang_file, _HANG, _P  # noqa: F401
from rewards import *  # noqa: F401,F403
from env import *  # noqa: F401,F403
from env import _make_env  # noqa: F401


class OpenMaps:
    """The maps TICK has open for the cars that change maps, shared by their processes. TICK's memory grew with every map
    it opened (2026-12-23: +1.3 GB after 11 openings, given back only much later), so a car that leaves a map keeps it open
    and the next car there only connects. One car at a time per open map, because its practice starts use the map's 64
    snapshots. With a car on every map they swap: one gives its map free and waits for the next car to take it.
    limit: at most this many open at once (open_limit: RAM); then the one nobody used for the longest time is closed."""

    def __init__(self, n_maps, n_cars, limit=None):
        import multiprocessing as mp
        self.n, self.cars = n_maps, n_cars           # rows: TICK's session id, map + 1, car + 1 (0 = nobody there), last use
        self.limit = max(limit or n_maps, n_cars + 1)
        self.a = mp.get_context("spawn").Array("Q", 4 * (n_maps + n_cars))   # TICK's ids go up to 2^64
        self.left = mp.get_context("spawn").RawArray("Q", n_maps)     # when a car last left each map: 1, 2, 3 ... (0 = no car yet)
        self.w = mp.get_context("spawn").RawArray("d", [1.0] * n_maps)     # driving time each map should get, relative (MapFocus)
        self.done, self.due = (mp.get_context("spawn").RawArray("d", n_maps) for _ in range(2))     # steps driven; steps / w
        self.bad = mp.get_context("spawn").RawArray("b", n_maps)      # maps TICK refused to open: left out until the next start

    def _rows(self):
        return np.frombuffer(self.a.get_obj(), np.uint64).reshape(-1, 4)

    def take(self, car, start, home=None, steps=1):
        """`car` leaves its map after `steps` and goes to the one with the fewest cars, of those to the one that has had the
        least driving for its weight, then the one that waited longest (none driven yet: the first from `start` on), not `home`
        -> (map, row, id or 0), or None: no other map is free, its own one now is."""
        old = 0
        with self.a.get_lock():
            t = self._rows()
            mine = t[:, 2] == car + 1                # also the map of a car that died and was replaced
            for m in t[mine, 1]:
                self.left[int(m) - 1] = max(self.left) + 1
                self.done[int(m) - 1] += steps
                self.due[int(m) - 1] += steps / self.w[int(m) - 1]
            t[mine, 2], t[mine, 3] = 0, np.maximum(t[mine, 3], self._now())    # keeps the time of a running test (any)
            t[(t[:, 2] == 0) & (t[:, 0] == 0)] = 0   # it died before the map was open
            cars = np.bincount(t[t[:, 2] > 0, 1].astype(np.int64), minlength=self.n + 1)[1:]
            free = {int(m) - 1: r for r, m in enumerate(t[:, 1]) if m and not t[r, 2]}       # open, nobody there
            more = np.count_nonzero(t[:, 1]) < max(self.n, self.cars)          # TICK may open another one
            ks = [m for m in ((start + j) % self.n for j in range(self.n))
                  if m != home and (more or m in free) and not self.bad[m]]
            if not ks:
                if all(self.bad):
                    raise RuntimeError("TICK refused to open every map in the list")
                return None
            k = min(ks, key=lambda m: (cars[m], self.due[m], self.left[m], -self.w[m]))
            if k not in free and free and np.count_nonzero(t[:, 1]) >= self.limit:
                r = min(free.values(), key=lambda x: t[x, 3])
                old, t[r] = int(t[r, 0]), 0
            else:
                r = int(free[k] if k in free else np.flatnonzero(t[:, 1] == 0)[0])
            t[r, 1:3] = k + 1, car + 1
            sid = int(t[r, 0])
        if old:
            self._shut(old)
        return k, r, sid

    @staticmethod
    def _now():
        return int(time.time() * 1000)

    @staticmethod
    def _shut(sid):
        try:
            Client(timeout=20).close_session(int(sid))
        except Exception as e:
            say(f"TICK did not close a map: {str(e)[:120]}")

    def swap(self):
        """True: every map had a car and one of them waits for another map."""
        t = self._rows()
        return self.cars >= self.n and bool(((t[:, 1] > 0) & (t[:, 2] == 0)).any())

    def opened(self, row, sid):
        self.a[4 * row] = int(sid)

    def refused(self, k, row):
        """TICK can't open map k (e.g. "map-invalid" after a game update): no car tries it again in this session."""
        with self.a.get_lock():
            self.bad[k] = 1
            self._rows()[row] = 0

    def any(self, k):
        """An open map k for the test driver (it takes no snapshots, so it can share one with a car); 0 = none."""
        with self.a.get_lock():                      # not while take() closes it
            t = self._rows()
            at = t[:, 1] == k + 1
            t[at, 3] = self._now() + 120_000         # in use for a whole test: the last one to be closed
            return int(t[at, 0].max()) if at.any() else 0

    def close(self):
        for sid in self._rows()[:, 0]:
            if sid:
                self._shut(sid)
        self._rows()[:] = 0


class MapFocus:
    """One AI for many maps: driving time by need. Each no-random lap from the start line gets a mark: 0 = not finished,
    1 = SLOW (20 %) or more behind the record .. 9 = at the record's pace (no record: every finish 9). A map's weight is
    1 + focus x (what its last 80 marks miss to 9, as a share); a new map gets 3 x the most until it has had 1.5M steps. So
    hard, slow, new and slipping maps get more driving, a map it drives fast less but never none: it always stays in the
    driving memory. focus 0 = every map the same. Kept in driving.json {map: [steps, marks "0379.."]}."""
    LAPS, NEW, NEW_X, SLOW = 80, 1_500_000, 3.0, 0.20

    def __init__(self, run_dir, records, opened, focus):
        """records: {map: record in ms or None}, in the order of `opened`'s maps."""
        slugs, self.records = list(records), records
        self.file, self.slugs, self.open, self.focus = Path(run_dir) / "driving.json", slugs, opened, float(focus)
        self.all = read_json(self.file)
        old = self._from_log(run_dir) if any(s not in self.all for s in slugs) else {}
        for s in slugs:
            self.all.setdefault(s, [self.NEW if s in old else 0, old.get(s, "")])
        self.base = {s: self.all[s][0] for s in slugs}
        self.t = self.told = 0.0
        self.update(time.time())

    def _from_log(self, run_dir):
        """The last laps per map from the end of events.jsonl: an AI from before driving.json."""
        out, f = {}, Path(run_dir) / "events.jsonl"
        if f.exists():
            with open(f, "rb") as fh:
                fh.seek(max(0, f.stat().st_size - 40_000_000))
                for line in fh:
                    if b'"lap"' in line and b'"greedy"' in line:
                        try:
                            e = json.loads(line)
                        except ValueError:
                            continue
                        if e.get("k") == "lap" and e.get("map") and not e.get("mid"):
                            out[e["map"]] = (out.get(e["map"], "") + self.mark(e["map"], e.get("ms")))[-self.LAPS:]
        return out

    def mark(self, slug, ms):
        if ms is None:
            return "0"
        rec = self.records.get(slug)
        return str(round(9 - 8 * min(max((ms / rec - 1) / self.SLOW, 0.0), 1.0))) if rec else "9"

    def add(self, slug, ms):
        """A no-random lap from the start line: its time, None = not finished."""
        self.all[slug][1] = (self.all[slug][1] + self.mark(slug, ms))[-self.LAPS:]

    def weight(self, slug):
        steps, laps = self.all[slug]
        if steps < self.NEW and self.focus:
            return self.NEW_X * (1 + self.focus)
        return 1 + self.focus * (1 - (sum(map(int, laps)) + 9) / (9 * len(laps) + 18))

    def update(self, now):
        if now - self.t < 30:
            return
        self.t = now
        for j, s in enumerate(self.slugs):
            self.all[s][0] = int(self.base[s] + self.open.done[j])
            self.open.w[j] = self.weight(s)
        write_json(self.file, self.all)
        if self.focus and len(self.slugs) > 1 and now - self.told > 1800:
            self.told, tot = now, sum(self.open.w)
            rows = sorted(zip(self.open.w, self.slugs), reverse=True)
            say("Driving time by need: " + ", ".join(f"{s.rsplit('_', 1)[0]} {100 * w / tot:.0f} %" for w, s in rows[:8])
                + (f", the other {len(rows) - 8} maps {100 * rows[-1][0] / tot:.1f}-{100 * rows[8][0] / tot:.1f} % each" if len(rows) > 8 else ""))


def open_limit(n_maps, n_cars, replay_gb):
    """How many maps TICK may keep open: ~0.2 GB each (measured 2026-12-23: 0.18) in the RAM that is free now, after the
    replay memory and ~4.5 GB for the cars (also inside TICK), learner, tester and Windows. psutil missing = no limit."""
    try:
        import psutil
        free = psutil.virtual_memory().available / 1e9
    except Exception:
        return n_maps
    k = min(max(int((free - replay_gb - 4.5) / 0.2), n_cars + 2), n_maps)
    if k < n_maps:
        say(f"TICK keeps {k} of the {n_maps} maps open at a time ({free:.1f} GB of RAM free). Closing Chrome, Discord or the "
            "game before Start lets it keep more, which saves opening them again.")
    return k


def car_worker(cfg, run_dir, conn, rot=None):
    """One car in its own process. Steps as soon as it gets an action; resets by itself when a lap ends.
    Replies (obs, reward, done, info, timing) where timing = (TICK, observation, rest of env, waited for action).
    After a {"net"} message the info also has "q": the driving network's action values for that observation (npq.py).
    rot (map pool): {"maps": [(cfg, run_dir), ...], "start": i, "stride": k, "every": N, "open": OpenMaps}: car i drives
    maps[start] and moves on to the map that waited longest (OpenMaps.take; `stride`: only among new maps) every N laps (only when there are more
    maps than such cars). With a car on every map, one that has driven half its time there already swaps.
    "steps" instead of "every": it moves on at the end of the lap in which it has driven that many steps there, so a map
    with short laps (early crashes) gets as much driving as a long one."""
    raise_priority()
    try:
        idx, laps, driven = 0, 0, 0

        def next_map(start, home=None):
            t0 = time.time()
            while True:
                got = rot["open"].take(rot["start"], start % len(rot["maps"]), home, max(driven, 1))
                if got is None:
                    time.sleep(0.02)
                    if time.time() - t0 > 10:        # nobody to swap with: back to its own map
                        home = None
                    continue
                k, row, sid = got
                c, d = rot["maps"][k]
                about(c.get("_slug"))
                try:
                    e = TMEnv(dict(c, _sid=sid), d)
                except TickError as ex:
                    if not getattr(ex, "status", 1):   # 0 = TICK itself can't be reached: not the map's fault
                        raise
                    say(f"TICK can't open this map, it is left out until the next start: {str(ex)[:120]}"
                        + tick_version_hint(str(ex)))
                    rot["open"].refused(k, row)
                    continue
                rot["open"].opened(row, e.session.id)
                return k, e
        if rot:
            idx, env = next_map(rot["start"])
        else:
            env = TMEnv(cfg, run_dir)
        obs, _ = env.reset()
        conn.send(("ready", obs, int(env.observation_space.shape[0]), [int(x) for x in env.nvec],
                   int(env.n_seg), bool(env.analog), env.no_slide))
        waited, spawn, net = 0.0, False, None
        while True:
            w0 = time.perf_counter()
            msg = conn.recv()
            waited = time.perf_counter() - w0
            if msg is None:
                break
            if isinstance(msg, dict) and set(msg) == {"spawn"}:   # control (no reply): next lap from the spawn
                spawn = bool(msg["spawn"])
                continue
            if isinstance(msg, dict) and "net" in msg:            # control (no reply): work out the action values here
                try:
                    net = npq.CarNet(**msg["net"])
                except Exception as e:                            # the main process works them out, as without this
                    say(f"A car can't read the driving network ({type(e).__name__}: {str(e)[:100]})")
                continue
            if isinstance(msg, dict) and ("branch" in msg or "restore" in msg):   # search: one reply, not a step
                r0 = time.perf_counter()
                try:
                    if "branch" in msg:
                        env.trial = True
                        obs = env.branch_save()
                    else:
                        obs = env.branch_restore()
                    rep = (obs, 0.0, False, {"restored": True})
                except Exception as e:                 # TICK hiccup / snapshot lost: new lap, search starts over
                    env.trial = False
                    if isinstance(e, (TransportError, TimeoutError, ConnectionError)):
                        env._connect()
                    obs, _ = env.reset()
                    rep = (obs, 0.0, True, {"end": "car restarted", "finished": False, "race_ms": 0, "cp": 0,
                                            "cp0": 0, "TimeLimit.truncated": True})
                if net is not None:
                    rep[3]["q"] = net(obs)
                conn.send(("step",) + rep + ((time.perf_counter() - r0, 0.0, 0.0, waited),))
                continue
            if isinstance(msg, dict):                  # {"commit": a}: leave trial mode, then step a as usual
                env.trial = False
                msg = msg["commit"]
            if isinstance(msg, tuple):                 # (action, coverage update from the main process)
                msg, cov = msg
                env.set_cov(cov)
            tm0 = dict(env.tm)
            driven += 1
            obs, r, term, trunc, info = env.step(msg)
            done = term or trunc
            tm1 = info.get("tm", env.tm)
            tm = tuple(tm1[k] - tm0[k] for k in ("tick", "obs", "env")) + (waited,)
            if done:
                info["terminal_observation"] = obs
                info["TimeLimit.truncated"] = bool(trunc and not term)
            if done and not env.trial:                 # trial mode: no reset, the next message is a restore
                r0 = time.perf_counter()
                laps += 1
                if (rot and len(rot["maps"]) > rot["stride"]
                        and (driven >= rot["steps"] / (1 + rot["open"].swap()) if "steps" in rot
                             else laps % rot["every"] == 0)):          # next pool map
                    env.close()
                    (idx, env), driven = next_map(idx + rot["stride"], idx), 0
                env.spawn_next = spawn
                obs, _ = env.reset()
                tm = (tm[0] + time.perf_counter() - r0,) + tm[1:]     # reset = TICK work
                info["no_slide"] = env.no_slide                       # the lap that starts now, not the one that ended
            if net is not None:
                q0 = time.perf_counter()
                info["q"] = net(obs)
                tm = tm[:2] + (tm[2] + time.perf_counter() - q0, tm[3])     # counted with the rewards
            conn.send(("step", obs, r, done, info, tm))
        env.close()
    except (EOFError, KeyboardInterrupt, BrokenPipeError):
        pass
    except Exception as e:
        try:
            conn.send(("error", f"{type(e).__name__}: {str(e)[:200]}"))
        except Exception:
            pass


class CarPool:
    """Cars in their own processes, NOT in lock-step: each car gets its next action as soon as its own step is back,
    so nobody waits for the slowest car. Per-car order is kept (results of a car arrive in its step order)."""

    DEADLINE = float(os.environ.get("TMAI_CAR_DEADLINE", 120))   # a car step taking longer = hung car, replaced
    # (a reset that builds mid-track starts replays a whole lap: on long maps the deadline grows, see __init__)

    def __init__(self, cfg, run_dir, n, specs=None, coverage=True):
        """specs: per car (cfg, run_dir, rot) to give cars their own maps (base runs, pool cars); None = all alike."""
        import multiprocessing as mp
        from multiprocessing.connection import wait
        self._wait, self.cfg, self.run_dir = wait, cfg, str(run_dir)
        self.specs = specs or [(cfg, str(run_dir), None)] * n
        if "TMAI_CAR_DEADLINE" not in os.environ:
            self.DEADLINE = max(120.0, 3.0 * time_budget(cfg))
        self.ctx = mp.get_context("spawn")
        self.n, self.conns, self.procs = n, [None] * n, [None] * n
        self.nets = {}                               # car -> its {"net"} message (share_net), again for a replaced car
        for i in range(n):
            self._spawn(i)
        self.first_obs, self.no_slide = [None] * n, [False] * n       # of each car's first lap
        self.sent = [None] * n                       # when each car got its action (None = not stepping)
        self.prof = np.zeros(5)                      # summed seconds: tick, obs, env, waited for action; + steps
        self.replaced, self.fails = 0, {}
        self.cov = (Coverage(cfg, run_dir) if coverage and cfg.get("run_type") != "base" and uses_coverage(run_dir)
                    else None)               # only runs that still use the legacy novelty terms; base runs: none
        self.cov_sent = [-1] * n
        for i in range(n):
            self.first_obs[i] = self._ready(i)
        self.idx = {id(c): i for i, c in enumerate(self.conns)}

    def _spawn(self, i):
        a, b = self.ctx.Pipe()
        c_cfg, c_dir, rot = self.specs[i]
        import boot
        p = self.ctx.Process(target=boot.car, args=(c_cfg, str(c_dir), b, rot), daemon=True)
        # one BLAS thread per car: the cars are the parallel part. Set here because numpy reads it when it loads, before any
        # code of ours runs in the car. PPO's cars too: they do no large matrix products
        old = {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
        os.environ.update(dict.fromkeys(old, "1"))
        try:
            p.start()
        finally:
            for k, v in old.items():
                os.environ.pop(k) if v is None else os.environ.update({k: v})
        b.close()
        self.conns[i], self.procs[i] = a, p

    def _ready(self, i, timeout=600, close_on_error=True):
        c, t0 = self.conns[i], time.time()
        timeout = max(timeout, 5.0 * time_budget(self.cfg))
        while not c.poll(5.0):                     # keep the freeze guard fed while a car starts up
            watchdog()
            if time.time() - t0 > timeout:
                raise RuntimeError(f"car {i + 1} did not start within {timeout:.0f} s")
        m = c.recv()
        if m[0] == "error":
            if is_low_memory(m[1]):
                self.close()
                raise LowMemory(LOW_MEM_MSG)
            if close_on_error:
                self.close()
            raise RuntimeError(f"car {i + 1} could not start: {m[1]}{tick_version_hint(m[1])}")
        self.dim, self.nvec, self.n_seg = m[2], m[3], m[4]
        self.analog = bool(m[5]) if len(m) > 5 else False
        self.no_slide[i] = m[6]
        return m[1]

    def replace(self, i, quiet=False):
        """Kill a hung car and start a fresh one in its place; returns the new car's first observation."""
        if not quiet:
            say(f"Car {i + 1} did not answer for {self.DEADLINE:.0f} s: replacing it with a fresh one.")
        try:
            self.procs[i].terminate()
            self.procs[i].join(timeout=10)
        except Exception:
            pass
        while True:                                # a fresh car can fail to start too (TICK timeout): retry
            self._spawn(i)
            try:
                obs = self._ready(i, close_on_error=False)
                break
            except LowMemory:
                raise
            except RuntimeError as e:
                now = time.time()
                f = [t for t in self.fails.get(i, []) if now - t < self.FAIL_WINDOW] + [now]
                self.fails[i] = f
                if len(f) >= self.FAIL_MAX:
                    self.close()
                    raise RuntimeError(f"car {i + 1} failed {len(f)} times in {self.FAIL_WINDOW / 60:.0f} min "
                                       f"(last: {e})")
                say(f"Replacement car {i + 1} did not start ({str(e)[:80]}); trying again.")
                try:
                    self.procs[i].terminate()
                except Exception:
                    pass
                time.sleep(5)
        self.idx = {id(c): j for j, c in enumerate(self.conns)}
        self.sent[i] = None
        self.cov_sent[i] = -1
        self.replaced += 1
        if i in self.nets:
            self.control(i, self.nets[i])
        return obs

    FAIL_MAX, FAIL_WINDOW = 3, 300.0                  # the same car failing 3 times in 5 min stops the run

    def _car_failed(self, i, why):
        if is_low_memory(why):                       # more cars would only make it worse: stop cleanly
            self.close()
            raise LowMemory(LOW_MEM_MSG)
        now = time.time()
        f = [t for t in self.fails.get(i, []) if now - t < self.FAIL_WINDOW] + [now]
        self.fails[i] = f
        if len(f) >= self.FAIL_MAX:
            self.close()
            raise RuntimeError(f"car {i + 1} failed {len(f)} times in {self.FAIL_WINDOW / 60:.0f} min (last: {why})")
        say(f"Car {i + 1} failed ({why}): replacing it with a fresh one, training goes on.")
        obs = self.replace(i, quiet=True)
        return (i, obs, 0.0, True, {"end": "car restarted", "finished": False, "race_ms": 0, "cp": 0, "cp0": 0,
                                    "TimeLimit.truncated": True})

    def hung(self):
        """Results for cars stuck past the deadline: (car, fresh obs, 0 reward, done, info) after replacing them."""
        now, out = time.time(), []
        for i, t in enumerate(self.sent):
            if t is not None and now - t > self.DEADLINE:
                obs = self.replace(i)
                out.append((i, obs, 0.0, True, {"end": "car restarted", "finished": False, "race_ms": 0, "cp": 0,
                                                "cp0": 0, "TimeLimit.truncated": True}))
        return out

    def send(self, i, action):
        self.sent[i] = time.time()
        if isinstance(action, dict):                   # search messages (branch / restore / commit): as they are
            self.conns[i].send(action)
            return
        if self.cov is not None and self.cov_sent[i] != self.cov.ver:      # coverage changed: send it along
            self.cov_sent[i] = self.cov.ver
            self.conns[i].send((np.asarray(action), self.cov.payload()))
            return
        self.conns[i].send(np.asarray(action))

    def control(self, i, msg):
        """Send car i a control dict (no reply), e.g. {"spawn": True}: its next lap starts at the spawn."""
        try:
            self.conns[i].send(msg)
        except (OSError, BrokenPipeError, EOFError):
            pass

    def share_net(self, cars, net):
        """These cars work out the action values themselves from now on. net: the arguments of npq.CarNet."""
        self.nets = {i: {"net": net} for i in cars}
        for i in cars:
            self.control(i, self.nets[i])

    def poll(self, timeout=1.0):
        """Results that are back: list of (car, obs, reward, done, info)."""
        out = []
        for c in self._wait(self.conns, timeout):
            i = self.idx[id(c)]
            try:
                m = c.recv()
            except (EOFError, OSError):
                m = ("error", "the car process stopped unexpectedly")
            if m[0] == "error":                       # e.g. TransportError timeout: replace the car, keep training
                out.append(self._car_failed(i, m[1]))
                continue
            _, obs, r, done, info, tm = m
            self.sent[i] = None
            if done and self.cov is not None and info.get("cov") and not info.get("pool"):
                try:
                    self.cov.add(info["cov"])
                except Exception as e:                                       # never stops training
                    say(f"Coverage update failed: {str(e)[:80]}")
            if not info.get("restored"):              # branch / restore replies are not steps
                self.prof[:4] += tm
                self.prof[4] += 1
            out.append((i, obs, r, done, info))
        return out

    def take_prof(self):
        p, self.prof = self.prof, np.zeros(5)
        return p

    def close(self):
        if self.cov is not None:
            self.cov.save()
        for c in self.conns:
            try:
                c.send(None)
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        for o in {id(s[2]["open"]): s[2]["open"] for s in self.specs if s[2]}.values():
            o.close()


def make_pool_vecenv(cfg, run_dir, specs=None):
    """PPO's cars: lock-step like SubprocVecEnv (PPO's rollouts need it) but a hung car is replaced instead of
    freezing the whole training."""
    from stable_baselines3.common.vec_env.base_vec_env import VecEnv

    class PoolVecEnv(VecEnv):
        def __init__(self):
            self.pool = CarPool(cfg, run_dir, cfg["envs"], specs)
            self.cur = list(self.pool.first_obs)
            self.n_seg = self.pool.n_seg
            self.render_mode = None
            obs_space = spaces.Box(-10.0, 10.0, (self.pool.dim,), np.float32)
            VecEnv.__init__(self, cfg["envs"], obs_space, action_space(self.pool.nvec, self.pool.analog))

        def reset(self):
            return np.stack(self.cur)

        def step_async(self, actions):
            for i, a in enumerate(actions):
                self.pool.send(i, a)

        def step_wait(self):
            n = self.num_envs
            res = [None] * n
            while any(r is None for r in res):
                watchdog()
                for i, obs, r, done, info in self.pool.poll(1.0) + self.pool.hung():
                    if done and "terminal_observation" not in info:          # replaced car: last known state
                        info["terminal_observation"] = self.cur[i]
                    res[i] = (obs, r, done, info)
            self.cur = [r[0] for r in res]
            return (np.stack(self.cur), np.array([r[1] for r in res], np.float32), np.array([r[2] for r in res]),
                    [r[3] for r in res])

        def close(self):
            self.pool.close()

        def get_attr(self, attr_name, indices=None):
            if attr_name == "render_mode":
                return [None] * self.num_envs
            raise AttributeError(attr_name)

        def set_attr(self, attr_name, value, indices=None):
            pass

        def env_method(self, method_name, *a, indices=None, **k):
            return [None] * self.num_envs

        def env_is_wrapped(self, wrapper_class, indices=None):
            return [False] * self.num_envs

        def seed(self, seed=None):
            return [None] * self.num_envs

    return PoolVecEnv()


def prof_summary(car, wall, main=None, learner=None, tester=None, ticks=5):
    """One profiling record: where a car-step's time goes (ms per step) plus main / learner / tester numbers."""
    n = max(car[4], 1)
    rec = {"k": "prof", "steps_s": round(car[4] / max(wall, 1e-6), 1),
           "x": round(car[4] * ticks / 100.0 / max(wall, 1e-6), 1),
           "car_ms": {"tick": round(1000 * car[0] / n, 2), "obs": round(1000 * car[1] / n, 2),
                      "env": round(1000 * car[2] / n, 2), "wait": round(1000 * car[3] / n, 2)}}
    if main:
        rec["main_ms"] = {k: round(1000 * v / n, 3) for k, v in main.items()}
    if learner:
        rec["learner"] = learner
    if tester:
        rec["tester"] = tester
    return rec


def prof_line(rec):
    c = rec["car_ms"]
    s = (f"Speed {rec['x']:.1f}x real time ({rec['steps_s']:.0f} steps/s). Per car step: TICK {c['tick']:.1f} ms, "
         f"inputs {c['obs']:.1f} ms, rewards {'+ steering values ' if rec.get('own') else ''}{c['env']:.1f} ms, "
         f"waiting for an action {c['wait']:.1f} ms.")
    if rec.get("laps_h") is not None:
        s += f" {rec['laps_h']:.0f} laps/hour (a real-time AI on one PC: 1x real time, one car)."
    if rec.get("own") is not None:
        s += f" The cars worked out {rec['own']}% of their steering values themselves."
    if rec.get("learner"):
        L = rec["learner"]
        s += f" Learner: {L['ups']:.1f} updates/s ({L['device']}, busy {L['busy']:.0f}%, reuse x{L['reuse']:.1f})."
    if rec.get("tester"):
        T_ = rec["tester"]
        s += f" Tests: {T_['n']} in this period, {T_['avg_s']:.1f} s each."
    return s


def bench(cfg):
    """Drive 6/8/10/12 cars (gas + random steering, no learning) ~30 s each; print the speed; suggest a car count."""
    run_dir = cfgmod.run_dir(cfg)
    secs = float(os.environ.get("TMAI_BENCH_S", 30))
    counts = [int(x) for x in os.environ.get("TMAI_BENCH_CARS", "6,8,10,12").split(",")]
    raise_priority(tick_too=True)
    results, rng = [], np.random.default_rng(0)

    def run(n, lidar_every, depth=None):
        c = dict(cfg, mid_start_p=0.0, iqn_mid_start_p=0.0, lidar_every=lidar_every)
        if depth is not None:
            c["depth_view"] = depth
        pool = CarPool(c, run_dir, n, coverage=False)
        try:
            for i in range(n):
                pool.send(i, [rng.uniform(-0.2, 0.2) if pool.analog else rng.integers(8, 13), 0])
            t0, warm = time.time(), True
            while True:
                for i, *_ in pool.poll(1.0):
                    pool.send(i, [rng.uniform(-0.2, 0.2) if pool.analog else rng.integers(8, 13), 0])
                now = time.time()
                if warm and now - t0 > min(5.0, secs / 5):           # skip the start-up seconds
                    pool.take_prof()
                    t0, warm = now, False
                if not warm and now - t0 >= secs:
                    return prof_summary(pool.take_prof(), now - t0, ticks=cfg["ticks_per_step"])
        finally:
            pool.close()

    say(f"Benchmark: {', '.join(map(str, counts))} cars, {secs:.0f} s each (no learning) ...")
    for n in counts:
        try:
            rec = run(n, cfg["lidar_every"])
        except Exception as e:
            say(f"  {n} cars: failed ({str(e)[:100]})")
            continue
        results.append({"cars": n, **rec})
        say(f"  {n:2d} cars: {rec['steps_s']:7.0f} steps/s = {rec['x']:5.1f}x real time "
            f"(TICK {rec['car_ms']['tick']:.1f} ms per step)")
    best = max(results, key=lambda r: r["x"]) if results else None
    other = dother = None
    if best:
        le = 2 if cfg["lidar_every"] == 1 else 1
        try:
            other = run(best["cars"], le)
            say(f"  {best['cars']} cars with lidar every {le} step(s): {other['x']:.1f}x real time "
                f"(vs {best['x']:.1f}x with lidar every {cfg['lidar_every']})")
            other = {"lidar_every": le, **other}
        except Exception as e:
            say(f"  lidar comparison failed ({str(e)[:100]})")
        if cfg.get("algo") != "iqn" and depth_ok():          # what the depth picture costs (PPO)
            dv = not depth_on(cfg)
            try:
                dep = run(best["cars"], cfg["lidar_every"], dv)
                say(f"  {best['cars']} cars with the depth picture {'on' if dv else 'off'}: {dep['x']:.1f}x real time "
                    f"(vs {best['x']:.1f}x with it {'on' if not dv else 'off'})")
                dother = {"depth_view": dv, "x": dep["x"], "base_x": best["x"]}
            except Exception as e:
                say(f"  depth picture comparison failed ({str(e)[:100]})")
        say(f"Suggestion: {best['cars']} cars ({best['x']:.1f}x real time). Leave ~3 CPU threads for the learner, "
            "the tester and Windows.")
    write_json(run_dir / "bench.json", {"t": time.time(), "results": results, "best": best and best["cars"],
                                        "lidar_every": cfg["lidar_every"], "lidar_other": other,
                                        "depth_other": dother})
    return best
