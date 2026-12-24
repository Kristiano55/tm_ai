"""
Shared helpers + constants of tm_ai: telemetry groups, steering levels / action space, watchdog + freeze guard,
surface vocabulary, JSON / npy files, line geometry, PB trace, target line (build_guide), map waypoints.
"""
import argparse
import faulthandler
import json
import os
import shutil
import warnings
warnings.filterwarnings("ignore", message=r".*(get_schedule_fn|constant_fn).*")   # SB3 deprecation noise
import sys
import time
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from tickgym import Action, Client, InputText, Lidar, TelemetryGroup, TransportError

import config as cfgmod

GROUPS = (TelemetryGroup.RACE | TelemetryGroup.VEHICLE
          | TelemetryGroup.DRIVETRAIN | TelemetryGroup.WHEELS)
GROUPS_EXTRA = GROUPS | TelemetryGroup.EFFECTS | TelemetryGroup.RUNTIME

# Extra observations, in the order they are appended after the 38 base features.
EXTRA_NAMES = (
    ["accel_x", "accel_y", "accel_z"] + [f"wheel_spin_{w}" for w in ("fl", "fr", "rl", "rr")] + ["icing"]
    + ["motion_alignment", "wall_hit", "roof_contact", "wetness", "surface_grip", "soft_surface", "on_ice", "in_water"]
    + ["accel_coef", "control_coef", "gravity_coef", "adherence_coef"]
    + ["turbo_level", "turbo_left", "reactor", "reactor_dir", "engine_off", "no_brakes", "no_steering", "no_grip",
       "fragile", "slow_motion", "cruise"]
    + ["ghost_delta", "ghost_speed", "ghost_speed_25m", "ghost_speed_60m", "speed_vs_ghost"]
    + ["track_fraction", "line_offset", "line_angle", "recent_hit", "airtime"]
)
N_BASE0 = 38                                  # features before the extras

# Steering levels (-127..127). "progressive" is fine near the centre (small corrections at speed)
# and coarse at the edges (hairpins only need "a lot"). Both have 21 levels.
_P = np.round(np.array([4, 8, 13, 19, 26, 35, 46, 60, 78, 100]) * 1.27).astype(int)
STEER_LEVELS = {
    "uniform": np.round(np.arange(-10, 11) * 12.7).astype(int),
    "progressive": np.concatenate([-_P[::-1], [0], _P]),
}


def steer_levels(n, mode="progressive"):
    """n steering levels (odd: 21, 31, 41) on the same curve as the 21-level sets (n = 21 gives them exactly)."""
    if int(n) == 3:                                                # keyboard: no steer / full left / full right
        return np.array([-127, 0, 127])
    half = (int(n) - 1) // 2
    base = STEER_LEVELS[mode][11:].astype(np.float64)              # the 10 positive levels
    pos = np.round(np.interp(np.linspace(1, 10, half), np.arange(1, 11), base)).astype(int)
    return np.concatenate([-pos[::-1], [0], pos])


_HANG = {"file": None, "pet": time.time(), "armed": 0.0, "guard": None}


def action_space(nvec, analog):
    """PPO/IQN action space: MultiDiscrete [steer level, mode], or with analog steering Box [steer -1..1, mode]."""
    if analog:
        return spaces.Box(np.array([-1.0, 0.0], np.float32), np.array([1.0, nvec[1] - 1], np.float32), dtype=np.float32)
    return spaces.MultiDiscrete(nvec)


def steer_value(a0, levels, analog):
    """Policy steering output -> TM steering -127..127 (integer)."""
    if analog:
        return int(np.clip(np.round(float(a0) * 127.0), -127, 127))
    return int(levels[int(a0)])


def _hang_file():
    """runs/<run>/hang.txt, opened once and kept open (faulthandler writes to it from C, even when Python hangs)."""
    if _HANG["file"] is None:
        try:
            import config as _c
            d = _c.run_dir(_c.load())
            _HANG["file"] = open(d / "hang.txt", "a", encoding="utf-8")
        except Exception:
            _HANG["file"] = sys.stderr
    return _HANG["file"]


GAS, BRAKE = (0, 3), (2, 3)                      # throttle modes: 0 gas, 1 coast, 2 brake, 3 gas + brake
MODE_VEC = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1]], dtype=np.float64)   # last-action inputs (gas, coast, brake)
N_PRIV = cfgmod.N_PRIV                            # not from ppo_ext: that loads torch (~0.2-0.4 GB) into every car


def watchdog(seconds=90):
    """Re-armed while things move. If this process is stuck this long, all its threads' stacks go to hang.txt."""
    now = _HANG["pet"] = time.time()
    if now - _HANG["armed"] < 1.0:                    # re-arming starts a thread: once a second is enough
        return
    _HANG["armed"] = now
    try:
        faulthandler.cancel_dump_traceback_later()
        faulthandler.dump_traceback_later(seconds, repeat=False, file=_hang_file())
    except Exception:
        pass


def watchdog_off():
    """Before a wait that may legitimately last long (an idle tester waiting for its next test): no hang dump."""
    _HANG["armed"] = 0.0
    try:
        faulthandler.cancel_dump_traceback_later()
    except Exception:
        pass


def full_lap_done(run_dir):
    """True once this run has a champion or its events show a finished FULL lap (not a mid-track start, not a pool
    or search car). best_run.json alone is not enough: champion tests ran on caelid_v2 with 0 full finishes."""
    run_dir = Path(run_dir)
    if read_json(run_dir / "best.json").get("champion_ms"):
        return True
    try:
        with open(run_dir / "events.jsonl", "rb") as f:
            for line in f:
                if b'"k": "lap"' in line[:20] and b'"ms": null' not in line and b'"mid": 0' in line \
                        and b'"pool": 1' not in line and b'"search": 1' not in line:
                    return True
    except OSError:
        pass
    return False


def freeze_guard(run_dir, seconds=180):
    """Trainer only: a thread that notices when the main loop stops calling watchdog() for `seconds`. It writes all
    stacks to hang.txt, marks status.json "froze" (the dashboard restarts the run), stops the child processes and
    exits. Works on Windows (no signals needed)."""
    if _HANG["guard"] is not None:
        return
    import threading
    run_dir = Path(run_dir)
    _HANG["pet"] = time.time()

    def loop():
        while True:
            time.sleep(5)
            idle = time.time() - _HANG["pet"]
            if idle < seconds:
                continue
            try:
                f = _hang_file()
                f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} trainer froze ({idle:.0f} s without progress) ===\n")
                f.flush()
                faulthandler.dump_traceback(file=f, all_threads=True)
                f.flush()
            except Exception:
                pass
            try:
                st = read_json(run_dir / "status.json")
                write_json(run_dir / "status.json", {**st, "state": "froze", "heartbeat": time.time(),
                                                     "reason": f"froze ({idle:.0f} s without progress)",
                                                     "pid": os.getpid()})
                say(f"Training froze ({idle:.0f} s without progress); stacks in hang.txt. Exiting so it can restart.")
            except Exception:
                pass
            try:
                import multiprocessing as mp
                for c in mp.active_children():
                    c.terminate()
            except Exception:
                pass
            os._exit(3)

    _HANG["guard"] = threading.Thread(target=loop, daemon=True, name="freeze-guard")
    _HANG["guard"].start()


# --- surface vocabulary: material / gameplay ids -> fixed one-hot slots, shared by ALL runs -------------------
N_SURF = 16                                   # slots per vocabulary; slot 16 = "other" (any id beyond the first 16)
VOCAB_FILE = cfgmod.ROOT / "runs" / "_materials.json"
_VOCAB = {"material": {}, "gameplay": {}, "camera": {}, "material2": {}, "m": None}   # camera: IQN v2's own (scenery ids)
# material2 = second material page (surf_more runs): 16 more slots for ids that are "other" on the full first page


def _vocab_load():
    try:
        m = os.path.getmtime(VOCAB_FILE)
    except OSError:
        return
    if m == _VOCAB["m"]:
        return
    d = read_json(VOCAB_FILE)
    for kind in ("material", "gameplay", "camera", "material2"):
        _VOCAB[kind] = {int(k): int(v) for k, v in (d.get(kind) or {}).items()}
    _VOCAB["m"] = m


def surface_slot(kind, sid):
    """Slot (0..16) of a surface id. New ids get the next free slot, in order of first appearance, written to
    runs/_materials.json under a lock file so every car, run and later model maps an id to the same input."""
    sid = int(sid)
    voc = _VOCAB[kind]
    if sid in voc:
        return voc[sid]
    _vocab_load()
    if sid in _VOCAB[kind]:
        return _VOCAB[kind][sid]
    lock = VOCAB_FILE.with_suffix(".lock")
    try:
        VOCAB_FILE.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return N_SURF
    for _ in range(200):                                   # ~2 s
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(lock) > 10:     # stale lock (crashed process)
                    os.unlink(lock)
            except OSError:
                pass
            time.sleep(0.01)
    else:
        return N_SURF                                      # could not lock: "other" this once
    try:
        d = read_json(VOCAB_FILE)
        d.setdefault("material", {})
        d.setdefault("gameplay", {})
        d.setdefault(kind, {})
        cur = {int(k): int(v) for k, v in d[kind].items()}
        if sid not in cur:
            cur[sid] = len(cur) if len(cur) < N_SURF else N_SURF
            d[kind] = {str(k): v for k, v in cur.items()}
            d["note"] = "Surface ids -> input slots (0-15; 16 = other). Shared by all runs: never edit or reorder."
            write_json(VOCAB_FILE, d)
            say(f"New {kind} surface id {sid} -> input slot "
                + (str(cur[sid] + 1) if cur[sid] < N_SURF else "'other' (all 16 slots taken)"))
        _VOCAB[kind] = cur
        _VOCAB["m"] = os.path.getmtime(VOCAB_FILE)
    finally:
        os.close(fd)
        try:
            os.unlink(lock)
        except OSError:
            pass
    return _VOCAB[kind][sid]


MAPS_FILE = cfgmod.ROOT / "runs" / "_maps.json"


def remember_map(uid, path, sha=None, run_dir=None):
    """Map UID -> local file (runs/_maps.json, used by verify / benchmark) and the run folder's map_info.json."""
    try:
        rec = {"uid": uid, "path": str(path), "sha256": sha, "name": Path(str(path)).name}
        if run_dir is not None and read_json(Path(run_dir) / "map_info.json").get("uid") != uid:
            write_json(Path(run_dir) / "map_info.json", rec)
        d = read_json(MAPS_FILE)
        if d.get(uid, {}).get("path") != str(path):
            MAPS_FILE.parent.mkdir(parents=True, exist_ok=True)
            d[uid] = rec
            write_json(MAPS_FILE, d)
    except Exception:                                      # file trouble must never stop training
        pass


def onehot_ids(kind, ids, valid=None):
    """[len(ids) * 17] one-hots; rows where valid is False stay all zero (e.g. a ray that hit nothing).
    kind "material2" (second page): only ids that are "other" on the first material page get a slot there."""
    out = np.zeros((len(ids), N_SURF + 1), np.float32)
    for i, sid in enumerate(ids):
        if valid is None or valid[i]:
            if kind == "material2" and surface_slot("material", sid) < N_SURF:
                continue
            out[i, surface_slot(kind, sid)] = 1.0
    return out.ravel()


ABOUT = [""]


def about(slug=None):
    """Runs over several maps: the messages of this process name this map from now on (None = no map)."""
    ABOUT[0] = f"{slug.rsplit('_', 1)[0]}: " if slug else ""


def say(msg):
    print(time.strftime("%H:%M:%S ") + ABOUT[0] + msg, flush=True)


class file_lock:
    """Cross-process lock next to a file (<file>.lock, O_EXCL; stale after 10 s). Gives up after ~2 s and runs
    unlocked rather than stalling a car."""

    def __init__(self, path):
        self.lock, self.fd = f"{path}.lock", None

    def __enter__(self):
        for _ in range(200):
            try:
                self.fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                return self
            except FileExistsError:
                try:
                    if time.time() - os.path.getmtime(self.lock) > 10:
                        os.unlink(self.lock)
                except OSError:
                    pass
                time.sleep(0.01)
            except OSError:
                return self
        return self

    def __exit__(self, *exc):
        if self.fd is not None:
            os.close(self.fd)
            try:
                os.unlink(self.lock)
            except OSError:
                pass
        return False


SECRET_PARTS = ("webhook", "token", "key", "secret")


def redact(cfg):
    """Copy of a config safe to write into run files (events.jsonl start event): any setting whose name contains
    webhook / token / key / secret becomes "***" (empty ones stay empty)."""
    return {k: ("***" if v and any(p in str(k).lower() for p in SECRET_PARTS) else v) for k, v in cfg.items()}


_WRITE_FAILED = set()


def replace_file(tmp, path):
    """os.replace that waits out a short file lock (Windows: the dashboard or antivirus is reading the file)."""
    for i in range(3):
        try:
            return os.replace(tmp, path)
        except PermissionError:
            time.sleep(0.05 * (i + 1))
    os.replace(tmp, path)


def write_json(path, obj):
    tmp = f"{path}.{os.getpid()}.tmp"                 # per process: cars writing the same file never share a temp
    for i in range(3):                                # Windows: a reader (dashboard, antivirus) can lock the file briefly
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(obj, f)
            os.replace(tmp, path)
            return
        except OSError as e:
            err = e
            time.sleep(0.05 * (i + 1))
    if str(path) not in _WRITE_FAILED:                # file trouble never stops training, but it is said once per file
        _WRITE_FAILED.add(str(path))
        say(f"Could not save {Path(path).name} ({str(err)[:80]}); training goes on")


def atomic_save(path, write, backup=True):
    """write(tmp_path) then rename over path; the previous file is kept as <name>.prev<ext> (one backup).
    A crash mid-write never leaves a half-written checkpoint."""
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    write(tmp)
    if backup and path.exists():
        replace_file(path, path.with_name(path.stem + ".prev" + path.suffix))
    replace_file(tmp, path)


LOW_MEM_MSG = ("Windows ran out of virtual memory (error 1455: the paging file is too small). Raise Windows virtual "
               "memory (System > About > Advanced system settings > Performance > Settings > Advanced > Virtual "
               "memory) or use fewer cars.")


class LowMemory(RuntimeError):
    """Out of (virtual) memory: the run stops cleanly with LOW_MEM_MSG instead of crashing."""


def is_low_memory(text):
    t = str(text).lower()
    return "1455" in t or "paging file" in t or "memoryerror" in t


def tickgym_needs():
    """(major, minor) of the TICK version the installed tickgym speaks: 1.3+ = TICK 3.6, older = 3.5."""
    try:
        from importlib.metadata import version
        v = tuple(int(x) for x in version("tickgym").split(".")[:2])
    except Exception:
        return (3, 6)
    return (3, 6) if v >= (1, 3) else (3, 5)


def tick_version_hint(text):
    """Plain-language advice when TICK and the installed tickgym speak different versions (TICK updates itself;
    tickgym 1.3 = TICK 3.6, tickgym 1.2 = TICK 3.5)."""
    t = str(text)
    if "PROTOCOL_VERSION" not in t and "SCHEMA_MISMATCH" not in t:
        return ""
    return (" -> TICK and tickgym don't match (TICK probably updated itself). Run 'python -m pip install -U tickgym' "
            "(tickgym 1.3 = TICK 3.6, tickgym 1.2 = TICK 3.5), then start_tick.bat or TICK Manager's Start Services.")


def tick_services_up():
    """True when TICK's data service (46321) and optimizer (46323) accept connections."""
    import socket
    for port in (46321, 46323):
        try:
            socket.create_connection(("127.0.0.1", port), 0.5).close()
        except OSError:
            return False
    return True


def _tick_http(method, port, path, key, body=None):
    """JSON call to a local TICK service with its key header (data service 46321, optimizer 46323)."""
    import urllib.request
    hdr = {"X-Tick-Data-Service-Key" if port == 46321 else "X-Tick-Optimizer-Key": key}
    data = None
    if body is not None:
        data, hdr["Content-Type"] = json.dumps(body).encode(), "application/json"
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method, headers=hdr)
    with urllib.request.urlopen(req, timeout=10) as r:
        txt = r.read()
    return json.loads(txt) if txt else None


def ensure_tick_services(log=print):
    """Windows: TICK's services are down (TICK Manager not started) -> start the installed TICK version's data service
    + optimizer ourselves on TICK's normal data folder, then hand the optimizer the game folders the data service knows
    (a fresh optimizer refuses maps with "game-resources-missing" until then). Only when that TICK version is the one
    tickgym speaks. Started once when dashboard + training both get here. Never raises."""
    try:
        la = os.environ.get("LOCALAPPDATA", "")
        cur = os.path.join(la, "TICK", "current-version")
        if os.name != "nt" or not os.path.exists(cur) or tick_services_up():
            return
        with open(cur) as f:
            ver = f.read().strip()
        need = tickgym_needs()
        if tuple(int(x) for x in ver.split(".")[:2]) != need:
            log(f"TICK services are not running and TICK {ver} does not match tickgym (needs TICK {need[0]}.{need[1]}): "
                "run 'python -m pip install -U tickgym', then start the services in TICK Manager")
            return
        vdir, data = os.path.join(la, "TICK", "versions", ver), os.path.join(la, "TickTASTool")
        exes = [os.path.join(vdir, "data-service", "TickDataService.exe"), os.path.join(vdir, "optimizer", "TickOptimizer.exe")]
        if not all(os.path.exists(x) for x in exes):
            log(f"TICK services are not running and TICK {ver}'s service files are missing: start them in TICK Manager")
            return
        mark = cfgmod.ROOT / "runs" / "_tick_started"     # dashboard + training may both get here: start it once
        if mark.exists() and time.time() - mark.stat().st_mtime < 30:
            for _ in range(40):
                if tick_services_up():
                    return
                time.sleep(0.5)
            return
        import secrets, subprocess
        mark.parent.mkdir(exist_ok=True)
        key = "tmai-" + secrets.token_hex(16)
        mark.write_text(ver)
        env = dict(os.environ,
                   TickDataService__ListenUrl="http://127.0.0.1:46321",
                   TickDataService__DatabasePath=os.path.join(data, "data", "tas-data.db"),
                   TickDataService__ApiKey=key, TickDataService__OptimizerOrigin="http://127.0.0.1:46323",
                   TickDataService__UserConfigPath=os.path.join(data, "config.yaml"),
                   TickOptimizer__ListenUrl="http://127.0.0.1:46323", TickOptimizer__ApiKey=key,
                   TickOptimizer__DataServiceOrigin="http://127.0.0.1:46321")
        fl = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)       # own console windows: they outlive training
        for exe in exes:
            subprocess.Popen([exe], cwd=os.path.dirname(exe), env=env, creationflags=fl)
            time.sleep(2)
        for _ in range(40):
            if tick_services_up():
                break
            time.sleep(0.5)
        else:
            log(f"Started TICK {ver}'s services but they did not come up within 20 s")
            return
        try:
            res = _tick_http("GET", 46321, "/api/game/resources", key)
            if res and res.get("gameData"):
                _tick_http("PUT", 46323, "/api/game/resources", key,
                           {k: res[k] for k in ("gameData", "userData", "packs")})
            else:
                log("TICK does not know the game folders yet: run the game once with TICK, or set them on TICK's Files page")
        except Exception as e:
            log(f"Could not give TICK's optimizer the game folders: {e}")
        log(f"Started TICK {ver}'s services (TICK Manager was not running; close these two windows before using "
            "TICK Manager's Start Services)")
    except Exception as e:
        log(f"Could not start the TICK services: {e}")


def run_rewards(run_dir):
    """The run's frozen reward weights (rewards.json in its folder or a parent folder up to runs/: base maps, pool
    maps and transfer tests share their run's file), or None = the weights in Settings."""
    if not run_dir:
        return None
    d, top = Path(run_dir).resolve(), (cfgmod.ROOT / "runs").resolve()
    while True:
        f = d / "rewards.json"
        if f.exists():
            w = read_json(f).get("weights")
            if w:
                return w
        if d == top or d.parent == d or top not in d.parents:
            return None
        d = d.parent


def read_json(path):
    try:
        with open(path, encoding="utf-8-sig") as f:   # -sig: Notepad / PowerShell add a BOM
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _f(obj, name, default=0.0):
    """Read one telemetry scalar; a field that is missing in this tickgym version reads as `default`."""
    try:
        return float(getattr(obj, name))
    except Exception:
        return default


def _cross(a, v):
    """np.cross(a, v) for one vector a and v [..., 3]: same numbers, a third of the time (several times per car step)."""
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    return np.stack([a[1] * z - a[2] * y, a[2] * x - a[0] * z, a[0] * y - a[1] * x], -1)


def to_car_frame(q, v):
    """Rotate world vector v into the car frame. q = world orientation (x, y, z, w)."""
    x, y, z, w = (float(c) for c in q)
    qv = np.array([-x, -y, -z])                      # conjugate = inverse rotation
    v = np.asarray(v, dtype=np.float64)
    t = 2.0 * _cross(qv, v)
    return v + w * t + _cross(qv, t)


def to_car_frame_many(q, vs):
    """to_car_frame for a batch of world vectors vs [N, 3] (same numbers, one numpy call)."""
    x, y, z, w = (float(c) for c in q)
    qv = np.array([-x, -y, -z])
    vs = np.asarray(vs, dtype=np.float64)
    t = 2.0 * _cross(qv, vs)
    return vs + w * t + _cross(qv, t)


# --- reference line (the driven path of a finished lap) ---------------------------------------
def make_line(xyz):
    """Smooth a driven path and thin it to ~1 m spacing."""
    p = np.asarray(xyz, dtype=np.float64)
    sm = np.array([p[max(0, i - 2):i + 3].mean(axis=0) for i in range(len(p))])
    sm[0], sm[-1] = p[0], p[-1]
    keep = [0]
    for i in range(1, len(sm)):
        if np.linalg.norm(sm[i] - sm[keep[-1]]) >= 1.0:
            keep.append(i)
    if keep[-1] != len(sm) - 1:
        keep.append(len(sm) - 1)
    return sm[keep]


def save_npy(path, arr):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        np.save(f, arr)
    replace_file(tmp, path)


def line_progress(pts, seg, cum, pos, di):
    """Nearest point on a polyline, searched forward from index di. Returns (metres along line, index)."""
    lo, hi = max(di - 10, 0), min(di + 150, len(pts) - 1)
    j = lo + int(np.argmin(np.linalg.norm(pts[lo:hi + 1] - pos, axis=1)))
    if j >= len(pts) - 1:
        return float(cum[-1]), j
    a = float(np.clip(np.dot(pos - pts[j], pts[j + 1] - pts[j]) / max(seg[j], 1e-3) ** 2, 0.0, 1.0))
    return float(cum[j] + a * seg[j]), j


def dense_line(pts):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return pts, seg, np.concatenate([[0.0], np.cumsum(seg)])


def trace_to_profile(dense, trace):
    """Where a driven lap was on the line at each tick: rows (metres along line, race tick)."""
    pts, seg, cum = dense
    di, ss = 0, []
    for p in np.asarray(trace)[:, :3]:
        s, di = line_progress(pts, seg, cum, p, di)
        ss.append(s)
    ss = np.maximum.accumulate(np.array(ss))
    keep = np.concatenate([[True], np.diff(ss) > 0.05])
    return np.stack([ss[keep], np.asarray(trace)[keep, 3]], axis=1)


def trace_record(g, actions, ticks=5, max_ticks=60000):
    """Play a recorded race (e.g. your PB) and log where the car was every `ticks` ticks.
    Rows: x, y, z, race tick, checkpoints taken. The inputs are only used to know where the run drove."""
    acts = sorted((Action(max(0, int(a.tick)), a.kind, a.value) for a in actions), key=lambda a: a.tick)
    t = g.reset(seed=0)
    hist, i = [], 0
    while True:
        hi = g.next_tick + ticks
        win = []
        while i < len(acts) and acts[i].tick < hi:
            win.append(acts[i])
            i += 1
        t = g.step(ticks, win)
        hist.append([*np.asarray(t.vehicle.position, dtype=np.float64), int(t.race.race_tick),
                     int(t.race.checkpoints_taken)])
        if t.finished or t.race.race_tick > max_ticks:
            break
    return np.array(hist), (int(t.race.race_time_ms) if t.finished else None)


def _cp_cuts(trace):
    tk = trace[:, 4]
    cuts = [0] + [i for i in range(1, len(tk)) if tk[i] > tk[i - 1]]
    if cuts[-1] != len(trace) - 1:
        cuts.append(len(trace) - 1)
    return cuts


START_WP_M = 30.0        # a waypoint group this close to the spawn is the start block, not a checkpoint


def _wp_kind(wp):
    for a in ("tag", "kind", "type", "waypoint_type", "role", "name"):
        v = getattr(wp, a, None)
        if v is not None:
            return str(v).lower()
    return ""


def map_targets(m, start):
    """Centres of the map's checkpoint groups (+ finish), WITHOUT the start block. A start block among the waypoints
    used to become "checkpoint 1" a few metres after the spawn: progress was capped there until it was "taken"
    (never), so driving on paid nothing, the stuck rule fired ~30 m out and the AI learned to stop pressing gas.
    Dropped: groups tagged start (not start/finish), and on one-lap maps any group within START_WP_M of the spawn."""
    groups, kinds = {}, {}
    for wp in m.waypoints:
        if wp.group_id is not None:
            groups.setdefault(wp.group_id, []).append(np.asarray(wp.vertices, dtype=np.float64).mean(axis=0))
            kinds.setdefault(wp.group_id, _wp_kind(wp))
    one_lap = int(getattr(m, "lap_count", 1) or 1) <= 1
    keep, dropped = [], []
    for g, c in groups.items():
        centre, k = np.mean(c, axis=0), kinds[g]
        tagged_start = "start" in k and "finish" not in k
        near = one_lap and float(np.linalg.norm((centre - start)[[0, 2]])) < START_WP_M
        (dropped if (tagged_start or near) else keep).append(centre)
    if not keep:                                    # never drop everything
        keep, dropped = [np.mean(c, axis=0) for c in groups.values()], []
    return keep, dropped


def own_on(run_dir):
    """The run drives its OWN line (champion close to the PB): own_line.json {on: true}."""
    return bool(run_dir) and bool(read_json(Path(run_dir) / "own_line.json").get("on"))


def pb_ms_of(cfg, run_dir):
    """Your PB in ms: the pb_seconds setting, else the traced PB file's time (None without either)."""
    if cfg.get("pb_seconds"):
        return float(cfg["pb_seconds"]) * 1000.0
    ms = read_json(Path(run_dir) / "pb_trace.json").get("ms") if cfg.get("pb_file") else None
    return float(ms) if ms else None


# --- checked target switches ----------------------------------------------------------------------------------
# The target (line, ghost, champion's lap) is rebuilt from each new champion. A rebuilt target can be bad for the
# network (caelid_8: 93 % -> 0 % finishes after one promotion). The last target that held up is kept in
# target_good/; a new target is checked by the next tests (target_check.json) and reverted when it makes laps fail.
TARGET_FILES = ("centerline.npy", "centerline.json", "profile.npy", "profile.json", "champ_trace.npy",
                "own_line.json")     # not champion_actions.json: Play champion + start points keep the newest champion
LINE_FILES = ("centerline.npy", "centerline.json", "profile.npy", "profile.json")
LINE_TOL_MS = 300.0          # repeatable champions: the no-random try must be within this of the best try
CHECK_TESTS, CHECK_FAILS = 3, 2


def target_check_on(cfg):
    return bool((cfg or {}).get("target_check", True))


def promote_ok(n_fin, n_tries, cfg):
    """Reliable target: a test may only move the target line + network if at least promote_min_finish of its tries finished."""
    if n_tries <= 0:
        return False
    return n_fin >= float((cfg or {}).get("promote_min_finish", 0.5)) * n_tries


def target_ms(run_dir):
    """Time of the test lap behind the target (champ_trace, own line, champion network). The champion itself can be faster:
    a lap from a test with too few finished tries is the champion, but no target."""
    b = read_json(Path(run_dir) / "best.json")
    return b.get("target_ms", b.get("champion_ms"))


def promote_margin_note(ms, champ, cfg):
    """promote_margin_ms: a faster test must beat the champion by MORE than this many ms. Returns '' when it may be
    promoted (also with no champion yet: the first champion always counts), else the log text."""
    m = int((cfg or {}).get("promote_margin_ms", 0))
    if champ is None or ms is None or champ - ms > m:
        return ""
    return f" ({champ - ms} ms faster than the champion: not promoted (margin {m} ms))"


def line_try(tries, best):
    """Line / ghost / champ_trace come from the no-random try (tries[0], seed None) when it finished within
    LINE_TOL_MS of the best try, else from the best try. champion_ms, champion actions and seed always come from best.
    tries: list of dicts with 'info' (finished, race_ms)."""
    g = tries[0] if tries else None
    if g is None or g is best or not g["info"].get("finished") or not best["info"].get("finished"):
        return best
    if g["info"]["race_ms"] - best["info"]["race_ms"] <= LINE_TOL_MS:
        return g
    return best


def _target_blocked(run_dir, ms):
    b = read_json(Path(run_dir) / "target_block.json")
    return bool(b) and ms is not None and b.get("blocked_ms") == ms


def save_good_target(run_dir):
    """Copy the current target files to run_dir/target_good/ (tmp dir, then swap). Refused while a check is pending:
    an unproven target is never a good one. Never raises."""
    run_dir = Path(run_dir)
    try:
        if (run_dir / "target_check.json").exists():
            return False
        tmp, dst, old = run_dir / "target_good.tmp", run_dir / "target_good", run_dir / "target_good.old"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        for n in TARGET_FILES:
            if (run_dir / n).exists():
                shutil.copy2(run_dir / n, tmp / n)
        write_json(tmp / "meta.json", {"champ_ms": target_ms(run_dir), "t": time.time()})
        shutil.rmtree(old, ignore_errors=True)
        if dst.exists():
            os.replace(dst, old)
        os.replace(tmp, dst)
        shutil.rmtree(old, ignore_errors=True)
        return True
    except OSError as e:
        say(f"Could not save the target line as good ({str(e)[:80]})")
        return False


def restore_target(run_dir, why, log=None):
    """Copy the target_good/ files back over the current target and block the champion whose line was bad.
    The champion itself (best.json, champion.pt/zip/txt) is NOT touched. True if restored. Never raises."""
    run_dir = Path(run_dir)
    try:
        src = run_dir / "target_good"
        if not (src / "meta.json").exists():
            return False
        good = read_json(src / "meta.json").get("champ_ms")
        chk = read_json(run_dir / "target_check.json")
        bad = chk.get("champ_ms") or target_ms(run_dir)
        for n in TARGET_FILES:
            if (src / n).exists():
                tmp = run_dir / (n + ".restore.tmp")
                shutil.copyfile(src / n, tmp)          # new mtime: the cars reload on mtime change
                os.replace(tmp, run_dir / n)
            elif n in LINE_FILES:
                (run_dir / n).unlink(missing_ok=True)
        write_json(run_dir / "target_block.json", {"blocked_ms": bad, "t": time.time()})
        (run_dir / "target_check.json").unlink(missing_ok=True)
        say(f"Target line from the {(bad or 0) / 1000:.3f} s champion made laps crash ({why}): back to the "
            + (f"{good / 1000:.3f} s line" if good else "line from before it"))
        if log:
            log(k="target", what="reverted", ms=bad, good_ms=good, why=why)
        return True
    except (OSError, ValueError) as e:
        say(f"Target restore failed ({str(e)[:80]})")
        return False


def target_promote_begin(run_dir, cfg, ms):
    """Call on a promotion BEFORE anything of the target is overwritten or rebuilt: the proven target is saved as good
    (not while a check is pending) and the block of an older champion is cleared."""
    run_dir = Path(run_dir)
    if not target_check_on(cfg):
        return
    (run_dir / "target_block.json").unlink(missing_ok=True)
    save_good_target(run_dir)


def target_check_start(run_dir, cfg, ms, recent=None):
    """Call on a promotion AFTER the target rebuild: the new target is unproven until CHECK_TESTS later tests. recent: this
    map's last 5 tests finished (1 / 0)? With fewer than 4 of 5 the next failures say nothing about the line: no check
    (universal_2: Blue finishes 35 % of its tests, all 3 of its new lines were "reverted")."""
    if recent is not None and sum(recent[-5:]) < 4:
        (Path(run_dir) / "target_check.json").unlink(missing_ok=True)
    elif target_check_on(cfg):
        write_json(Path(run_dir) / "target_check.json", {"champ_ms": ms, "tests": 0, "fails": 0, "t": time.time()})


def target_check_update(run_dir, finished, log=None):
    """Call on every test that is NOT a promotion while a check is pending. Returns 'reverted', 'proven' or None.
    2 failed tests within the first CHECK_TESTS tests -> restore_target; CHECK_TESTS tests with < 2 fails -> proven."""
    run_dir = Path(run_dir)
    f = run_dir / "target_check.json"
    chk = read_json(f)
    if not chk:
        return None
    try:
        chk["tests"] = int(chk.get("tests", 0)) + 1
        chk["fails"] = int(chk.get("fails", 0)) + (0 if finished else 1)
        if chk["fails"] >= CHECK_FAILS:
            ok = restore_target(run_dir, f"{chk['fails']} of {chk['tests']} tests did not finish", log)
            f.unlink(missing_ok=True)                  # restored or nothing to restore to: the check is over
            return "reverted" if ok else None
        if chk["tests"] >= CHECK_TESTS:
            f.unlink(missing_ok=True)
            say(f"New target line proven ({CHECK_TESTS} tests, {chk['fails']} did not finish)")
            if log:
                log(k="target", what="proven", ms=chk.get("champ_ms"), fails=chk["fails"])
            return "proven"
        write_json(f, chk)
        return None
    except (OSError, ValueError, TypeError):
        return None


def build_own_line(run_dir):
    """Target line + ghost = the champion's own lap (champ_trace.npy). Returns the champion ms or None.
    Not rebuilt from a champion whose line was reverted (target_block.json)."""
    run_dir = Path(run_dir)
    try:
        tr = np.load(run_dir / "champ_trace.npy")
    except (OSError, ValueError):
        return None
    ms = target_ms(run_dir)
    if tr.ndim != 2 or len(tr) < 10 or not ms or _target_blocked(run_dir, ms):
        return None
    line = make_line(tr[:, :3])
    prof = trace_to_profile(dense_line(line), tr)
    save_npy(run_dir / "centerline.npy", line)
    save_npy(run_dir / "profile.npy", prof)
    write_json(run_dir / "centerline.json", {"ms": int(ms), "own": True, "t": time.time()})
    write_json(run_dir / "profile.json", {"ms": int(ms)})
    return int(ms)


def own_line_update(cfg, run_dir, log=None, rolled=False, test_ms=None):
    """Yosh-style: with a PB file, the target follows your PB until the champion is within own_line_s of it; then the
    WHOLE target line (line, ghost, VCPs, mid-track starts) is the champion's own route, rebuilt with every new
    champion (champion_ghost). Back to the PB line if the champion is more than own_line_s behind the PB again, or
    on a rollback while the tests drive slower than that; after going back it switches again only with a new champion.
    Called by both testers after each test and once at training start (existing runs qualify on their next start)."""
    run_dir = Path(run_dir)
    lim = float(cfg.get("own_line_s", 2.0) or 0.0) * 1000.0
    f = run_dir / "own_line.json"
    st = read_json(f)
    if not cfg.get("pb_file") or not (run_dir / "pb_trace.npy").exists():
        return False
    champ, pb = target_ms(run_dir), pb_ms_of(cfg, run_dir)
    want = bool(lim > 0 and champ and pb and champ <= pb + lim and (run_dir / "champ_trace.npy").exists())
    if st.get("on") and (not want or (rolled and (test_ms is None or test_ms > pb + lim))):
        write_json(f, {"on": False, "blocked_champ": champ, "t": time.time()})
        r = build_guide(run_dir)
        why = "rollback" if want else f"the champion is more than {lim / 1000:g} s behind the PB"
        say(f"Back to the PB line ({why}; champion {champ / 1000:.3f} s, PB {pb / 1000:.3f} s)" if champ and pb
            else f"Back to the PB line ({why})")
        if log:
            log(k="target", what="pb_line", ms=champ, pb_ms=pb, why=why, ghost_ms=r[0] if r else None)
        return True
    if want and not st.get("on"):
        if st.get("blocked_champ") and champ >= st["blocked_champ"]:
            return False                                  # went back after a rollback: wait for a new champion
        ms = build_own_line(run_dir)
        if ms is None:
            return False
        write_json(f, {"on": True, "champ_ms": champ, "pb_ms": pb, "t": time.time()})
        say(f"Now using its own line (champion {champ / 1000:.3f} s, PB {pb / 1000:.3f} s)")
        if log:
            log(k="target", what="own_line", ms=champ, pb_ms=pb, ghost_ms=ms)
        return True
    return False


AI_SECTION_MAX_X = 1.3   # an AI section drive slower than 1.3x your PB's section time is no target (Shemesh: 84 s)


def section_route(run_dir, k, pb=None):
    """The AI's best real drive through section k as (duration ticks, label, rows) or None: sec_best_<k> (it must start
    with checkpoint count <= k and end on checkpoint k+1) or the best finished lap (best_trace, same checkpoint count as
    the PB) - the faster one, and only if <= AI_SECTION_MAX_X x the PB's own time for that section."""
    run_dir = Path(run_dir)
    try:
        pb = pb if pb is not None else np.load(run_dir / "pb_trace.npy")
    except (OSError, ValueError):
        return None
    pc = _cp_cuts(pb)
    if k + 1 >= len(pc):
        return None
    pb_dur = pb[pc[k + 1], 3] - (pb[pc[k], 3] if k else 0.0)
    out = []
    try:
        seg = np.load(run_dir / f"sec_best_{k}.npy")
        if (seg.ndim == 2 and seg.shape[1] >= 5 and len(seg) >= 3 and seg[0, 4] <= k and seg[-1, 4] >= k + 1
                and seg[-1, 3] > seg[0, 3]):
            out.append((seg[-1, 3] - seg[0, 3], "AI*", seg))
    except (OSError, ValueError):
        pass
    try:
        ai = np.load(run_dir / "best_trace.npy")
        ac = _cp_cuts(ai) if ai.ndim == 2 and ai.shape[1] >= 5 else []
        if len(ac) == len(pc) and ai[-1, 4] >= k + 1:
            out.append((ai[ac[k + 1], 3] - (ai[ac[k], 3] if k else 0.0), "AI", ai))
    except (OSError, ValueError):
        pass
    out = [c for c in out if 0 < c[0] <= AI_SECTION_MAX_X * max(pb_dur, 1.0)]
    return min(out, key=lambda c: c[0]) if out else None


def build_guide(run_dir):
    """Target line = per checkpoint section, the faster of your PB and the AI's best finished run.
    So the line starts as your PB and switches section by section wherever the AI finds something faster.
    Sections marked "ai" in sections.json (laps keep failing there on the PB/WR route) use the AI's own fastest
    drive through that section instead (best finished lap or best single section drive, sec_best_<k>.npy)."""
    run_dir = Path(run_dir)
    try:
        pb = np.load(run_dir / "pb_trace.npy")
    except (OSError, ValueError):
        return None
    srcs = {"PB": pb}
    try:
        ai = np.load(run_dir / "best_trace.npy")
        if ai.ndim == 2 and ai.shape[1] >= 5:
            srcs["AI"] = ai
    except (OSError, ValueError):
        pass
    cuts = {k: _cp_cuts(v) for k, v in srcs.items()}
    n = len(cuts["PB"]) - 1
    use = [k for k in srcs if len(cuts[k]) - 1 == n]          # same checkpoint count only
    modes = read_json(run_dir / "sections.json").get("mode", [])
    rows, t0, chosen = [], 0.0, []
    for j in range(n):
        # candidates: (duration, label, rows of the section, base tick)
        cand = []
        for k in use:
            tr, a, b = srcs[k], cuts[k][j], cuts[k][j + 1]
            dur = tr[b, 3] - (tr[a, 3] if j else 0.0)
            cand.append((dur, k, tr[a:b + 1] if j == n - 1 else tr[a:b], tr[a, 3] if j else 0.0))
        if j < len(modes) and modes[j] == "ai":
            pb_dur = next(c[0] for c in cand if c[1] == "PB")
            ai_c = [c for c in cand if c[1] != "PB" and c[0] <= AI_SECTION_MAX_X * max(pb_dur, 1.0)]
            try:
                seg = np.load(run_dir / f"sec_best_{j}.npy")
                if (seg.ndim == 2 and seg.shape[1] >= 5 and len(seg) >= 3 and seg[0, 4] <= j and seg[-1, 4] >= j + 1
                        and 0 < seg[-1, 3] - seg[0, 3] <= AI_SECTION_MAX_X * max(pb_dur, 1.0)):   # a real route
                    ai_c.append((seg[-1, 3] - seg[0, 3], "AI*", seg if j == n - 1 else seg[:-1], seg[0, 3]))
            except (OSError, ValueError):
                pass
            cand = ai_c or cand                                # no AI route through it yet: keep the PB
        dur, k, part, base = min(cand, key=lambda c: c[0])
        for r in part:
            rows.append([r[0], r[1], r[2], t0 + r[3] - base])
        t0 += dur
        chosen.append(k)
    comp = np.array(rows)
    if len(comp) < 10:
        return None
    line = make_line(comp[:, :3])
    prof = trace_to_profile(dense_line(line), comp)
    ms = int(round(t0 * 10))
    save_npy(run_dir / "profile.npy", prof)
    save_npy(run_dir / "centerline.npy", line)
    write_json(run_dir / "centerline.json", {"ms": ms, "guide": chosen, "t": time.time()})
    write_json(run_dir / "profile.json", {"ms": ms})
    return ms, chosen


FAIL_ENDS = ("stuck", "off-zone", "far off line", "behind ghost", "timeout")


# --- speed: process priority, asynchronous cars, benchmark ------------------------------------------
def raise_priority(tick_too=False):
    """Windows: "above normal" priority for this process (and TICK's, if found). Needs psutil; skipped quietly."""
    if os.name != "nt":
        return
    try:
        import psutil
        psutil.Process().nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
        if tick_too:
            for p in psutil.process_iter(["name"]):
                n = (p.info.get("name") or "").lower()
                if "tick" in n or "trackmania" in n:
                    try:
                        p.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
                    except Exception:
                        pass
    except Exception:
        pass


def time_budget(cfg):
    """Seconds a lap may take in the worst case (long maps need longer timeouts)."""
    return float(cfg["max_lap_seconds"])
