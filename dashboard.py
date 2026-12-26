"""
Control panel for the Trackmania AI.   python dashboard.py [--port 8765]

Shows live training stats and starts/stops training from the browser. Needs no extra packages.
"""
import argparse
import gzip
import hashlib
import json
import os
import subprocess

import numpy as np
import sys
import threading
import time
import webbrowser
from collections import deque
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import config as cfgmod

ROOT = cfgmod.ROOT
PROC = {"p": None, "kind": None, "rd": None}     # rd = run folder of the process (Settings may name another run by now)


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def alive():
    return PROC["p"] is not None and PROC["p"].poll() is None


def kill_proc(p=None):
    """Kill a training process (and its car workers). Pass the process to kill a specific one."""
    p = PROC["p"] if p is None else p
    if p is None or p.poll() is not None:
        return
    if sys.platform == "win32":       # also kills the car worker processes
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    else:
        p.terminate()


def downsample(items, n=2500):
    if len(items) <= n:
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


class Store:
    """Reads runs/<run>/events.jsonl incrementally."""

    def __init__(self):
        self.path, self.off = None, 0
        self.lock = threading.Lock()                         # page + Discord threads read at the same time
        self.clear()

    def clear(self):
        self.off = 0
        self.laps, self.tests, self.upds = [], [], []     # laps: (lap number, ms, greedy, t), last 2000 finished full laps
        self.best = None                                     # fastest full lap, ms
        self.fins = deque(maxlen=50)                         # full laps without search cars: finished?
        self.glaps = []                                      # IQN exploitation laps (no random actions): [n, s]
        self.n_all, self.n_mid, self.full = 0, 0, False      # full: same rule as common.full_lap_done
        self.since_test = 0                                  # laps since the last champion test (search laps don't count)
        self.rbs, self.ends = [], []
        self.targets = []                                    # reward target changes: ghost rebuilds, section switches
        self.sess_t0, self.sess_lap0, self.last_t = None, 0, None
        self.prof = None
        self.maps = {}                                       # one AI for every map: slug -> Store with that map's laps, tests
        self.notice = None

    def refresh(self, path):
        with self.lock:
            self._refresh(path)

    def _refresh(self, path):
        if path != self.path:
            self.path = path
            self.clear()
        try:
            size = path.stat().st_size
        except OSError:
            self.clear()
            return
        if size < self.off:
            self.clear()
        with open(path, "rb") as f:
            f.seek(self.off)
            data = f.read()
        end = data.rfind(b"\n")
        if end < 0:
            return
        self.off += end + 1
        for line in data[:end].splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            self._add(e)

    def _add(self, e):
        self.last_t = e.get("t")
        k, slug = e.get("k"), e.pop("map", None)
        if e.get("pool"):                              # pool cars of a map run: not this map's laps
            return
        if slug:                                       # its own lap numbers: 1, 2, 3 ... on that map
            m = self.maps.setdefault(slug, Store())
            m._add({**e, "lap_n": m.n_all} if k == "test" else e)
        if k == "start":
            self.sess_t0, self.sess_lap0 = e["t"], self.n_all
            self.notice = e.get("notice")
        elif k == "lap":
            self.n_all += 1
            self.since_test += not e.get("search")
            if e.get("x") is not None and e.get("end") != "finished":
                self.ends.append([e["x"], e["z"], e.get("end", ""), 1 if e.get("mid") else 0, e.get("t") or 0])
                del self.ends[:-3000]
            if e.get("mid"):
                self.n_mid += 1
            else:
                self.full = self.full or bool(e.get("ms") and not e.get("search"))
                if not e.get("search"):
                    self.fins.append(bool(e.get("ms")))
                if e.get("ms"):
                    self.best = min(self.best or e["ms"], e["ms"])
                    self.laps.append((self.n_all, e["ms"], 1 if e.get("greedy") else 0, e.get("t") or 0))
                    del self.laps[:-2000]
                if e.get("greedy") and e.get("ms"):
                    self.glaps.append([self.n_all, e["ms"] / 1000.0])
                    del self.glaps[:-2000]
        elif k == "test":
            self.since_test = 0
            self.tests.append({**e, "lap_n": int(e.get("lap_n") or 0) + self.sess_lap0})    # the trainer counts per session
        elif k in ("target", "section") and not slug:
            self.targets.append({"lap": self.n_all, "k": k, "what": e.get("what") or e.get("mode")})
            del self.targets[:-1000]
        elif k == "upd":
            self.upds.append(e)
        elif k == "prof":
            self.prof = e
        elif k == "rb":
            self.rbs.append(e.get("r", {}))
            del self.rbs[:-10]

    def finish_rate(self):
        """% of the last 50 laps from the start line that finished (search cars look ahead: they'd make it look better)."""
        return round(100 * sum(self.fins) / len(self.fins)) if self.fins else None


STORE = Store()


def _tail(path, n):
    """Last n lines of a text file without reading all of it (train.log grows for days)."""
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 200 * n))
        data = f.read().decode("utf-8", errors="replace")
    return data.splitlines()[-n:]


_MARKS = {"key": None, "marks": []}


def map_marks(rd):
    """Start, checkpoints and finish for the map card: where the PB (else the champion / best lap) trace's checkpoint
    counter went up; start = the trace's first point. Cached by file times."""
    for name in ("pb_trace.npy", "champ_trace.npy", "best_trace.npy"):
        f = rd / name
        if f.exists():
            break
    else:
        return []
    key = (str(f), f.stat().st_mtime)
    if _MARKS["key"] == key:
        return _MARKS["marks"]
    out = []
    try:
        import numpy as np
        tr = np.load(f)
        out.append({"k": "start", "name": "Start", "x": round(float(tr[0, 0]), 1), "z": round(float(tr[0, 2]), 1)})
        # every trace here ends at the finish: checkpoints = counter increments before the last row
        ups = [i for i in range(1, len(tr) - 1) if tr[i, 4] > tr[i - 1, 4]]
        for j, i in enumerate(ups):
            out.append({"k": "cp", "name": f"CP {j + 1}", "x": round(float(tr[i, 0]), 1), "z": round(float(tr[i, 2]), 1)})
        out.append({"k": "finish", "name": "Finish", "x": round(float(tr[-1, 0]), 1), "z": round(float(tr[-1, 2]), 1)})
    except Exception:
        out = []
    _MARKS.update(key=key, marks=out)
    return out


def track_outline(rd):
    try:
        import numpy as np
        pts = np.load(rd / "centerline.npy")
        step = max(1, len(pts) // 600)
        return [[round(float(p[0]), 1), round(float(p[2]), 1)] for p in pts[::step]]
    except Exception:
        return []


_SEC = {"key": None, "rows": []}


def _cuts(tr):
    tk = tr[:, 4]
    c = [0] + [i for i in range(1, len(tk)) if tk[i] > tk[i - 1]]
    if c[-1] != len(tr) - 1:
        c.append(len(tr) - 1)
    return c


def _lap_limit_warn(cfg, rd):
    """max_lap_seconds shorter than 1.3 x champion / PB: tests and good laps end 'timeout' (caelid_v2)."""
    try:                                             # same rule as rewards.lap_limit_warning (no torch here)
        pb = float(cfg.get("pb_seconds") or 0) * 1000 or (read_json(rd / "pb_trace.json").get("ms")
                                                         if cfg.get("pb_file") else None)
        ms = [x for x in (read_json(rd / "best.json").get("champion_ms"), pb) if x]
        need = 1.3 * max(ms) / 1000.0 if ms else 0.0
        if need and float(cfg["max_lap_seconds"]) < need:
            return [f"Max lap {cfg['max_lap_seconds']:g} s is less than 1.3 x the champion / PB time ({need:.0f} s): "
                    "champion tests and good laps get cut off as 'timeout'. Raise 'Max lap (s)'."]
    except Exception:
        pass
    return []


def section_rows(rd):
    """Per checkpoint section: your PB/WR split, the AI's best split, failure rate, target in use."""
    sj = read_json(rd / "sections.json")
    files = ([rd / "pb_trace.npy", rd / "best_trace.npy", rd / "centerline.json", rd / "own_line.json"]
             + sorted(rd.glob("sec_best_*.npy")))
    key = (str(rd), sj.get("t"), tuple((f.name, f.stat().st_mtime) for f in files if f.exists()))
    if key == _SEC["key"]:
        return _SEC["rows"]
    n = int(sj.get("n") or 0)
    pb = ai = None
    try:
        pb = np.load(rd / "pb_trace.npy")
    except (OSError, ValueError):
        pass
    try:
        ai = np.load(rd / "best_trace.npy")
    except (OSError, ValueError):
        pass

    def splits(tr):
        if tr is None or tr.ndim != 2 or tr.shape[1] < 5:
            return []
        c = _cuts(tr)
        return [(tr[c[j + 1], 3] - (tr[c[j], 3] if j else 0.0)) / 100.0 for j in range(len(c) - 1)]

    pbs, ais = splits(pb), splits(ai)
    n = max(n, len(pbs))
    guide = pb is not None
    own = bool(read_json(rd / "own_line.json").get("on"))
    chosen = read_json(rd / "centerline.json").get("guide") or []      # per section: PB / AI / AI* (build_guide)
    full = sj.get("full") or []
    rows = []
    for k in range(n):
        best = ais[k] if k < len(ais) and len(ais) == n else None
        try:
            seg = np.load(rd / f"sec_best_{k}.npy")
            d = (seg[-1, 3] - seg[0, 3]) / 100.0
            best = d if best is None else min(best, d)
        except (OSError, ValueError, IndexError):
            pass
        modes, rates, laps = sj.get("mode") or [], sj.get("rate") or [], sj.get("laps") or []
        m = modes[k] if k < len(modes) else "pb"
        rate = rates[k] if k < len(rates) else None
        if own or not guide:
            tgt = "its own line (champion)"
        elif m == "ai":
            tgt = f"AI route (fallback: {round((rate or 0) * 100)}% fail)"
        elif m == "try":
            tgt = "PB/WR (retrying)"
        elif k < len(chosen) and str(chosen[k]).startswith("AI"):
            tgt = "AI route (faster)"
        else:
            tgt = "PB/WR"
        nl = laps[k] if k < len(laps) else 0
        rows.append({"k": k + 1, "pb": round(pbs[k], 2) if k < len(pbs) else None,
                     "ai": round(best, 2) if best is not None else None,
                     "rate": rate, "laps": nl, "target": tgt,
                     # only mid-track (practice) starts got here so far, no lap from the start line
                     "practice_only": bool(nl) and k < len(full) and not full[k]})
    _SEC.update(key=key, rows=rows)
    return rows


HUB_CACHE = cfgmod.ROOT / "runs" / "_hub" / "index.json"


def hub_state(refresh=False):
    """The hub index (cached in runs/_hub/index.json, like tm_ai.py hub), my lineage, hub log tail."""
    cfg = cfgmod.load()
    err = None
    if refresh or not HUB_CACHE.exists():
        try:
            import urllib.request
            req = urllib.request.Request(cfg["hub_index_url"], headers={"User-Agent": "tm_ai-dashboard"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.loads(r.read(50 * 1024 * 1024).decode("utf-8"))
            HUB_CACHE.parent.mkdir(parents=True, exist_ok=True)
            tmp = HUB_CACHE.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, HUB_CACHE)
        except Exception as e:
            err = f"could not load {cfg['hub_index_url']}: {str(e)[:120]}"
    idx = read_json(HUB_CACHE)
    mine = set()
    for f in list((cfgmod.ROOT / "runs").glob("*/base.json")) + list((cfgmod.ROOT / "runs" / "_base").glob("*/base.json")):
        b = read_json(f).get("base_id")
        if b:
            mine.add(b)
    try:
        log = (cfgmod.ROOT / "runs" / "_hub" / "hub.log").read_text(encoding="utf-8", errors="replace").splitlines()[-8:]
    except OSError:
        log = []
    user = cfg.get("github_user", "")
    return {"index": idx, "error": err, "age_s": round(time.time() - HUB_CACHE.stat().st_mtime) if HUB_CACHE.exists() else None,
            "lineage": sorted(mine), "user": user, "repo": cfg["hub_repo"],
            "verifier": bool(user) and user.lower() in [v.lower() for v in idx.get("verifiers") or []],
            "busy": alive(), "log": log}


_RUNS = {"t": 0.0, "v": []}


def runs_cached():
    """Existing runs for the run picker (refreshed every 10 s)."""
    if time.time() - _RUNS["t"] > 10:
        _RUNS.update(t=time.time(), v=safe(cfgmod.list_runs))
    return _RUNS["v"]


def safe(fn, *a):
    try:
        return fn(*a)
    except Exception:
        return []


def map_name(path):
    return Path(path.replace(chr(92), "/")).name.removesuffix(".Map.Gbx")


def map_rows(cfg, rd):
    """One AI for every map: one row per map in the list."""
    rows = []
    for e in cfg["map_pool"]:
        slug = cfgmod.map_slug(e["map"])
        md, m = rd / "maps" / slug, STORE.maps.get(slug) or Store()
        ms = read_json(md / "best.json").get("champion_ms")
        lap = sorted(s for _, s in m.glaps[-20:])
        rows.append({"name": map_name(e["map"]), "slug": slug,
                     "pb": e.get("pb_seconds") or ((read_json(md / "pb_trace.json").get("ms") or 0) / 1000.0) or None,
                     "champ": ms / 1000.0 if ms else None, "typical": lap[len(lap) // 2] if lap else None,
                     "tests": len(m.tests), "laps": m.n_all, "fin": m.finish_rate()})
    return rows


def shown_map(cfg, slug):
    """One AI for every map: the settings with the map the page shows (else the one Play champion takes)."""
    e = next((e for e in cfg["map_pool"] if cfgmod.map_slug(e["map"]) == slug), None) or cfgmod.play_entry(cfg)
    return cfgmod.map_cfg(cfg, e) if e else cfg


def build_state(slug=None):
    """slug: with one AI for every map, the map whose laps, tests, sections ... are shown."""
    cfg = cfgmod.load()
    rd = cfgmod.run_dir(cfg)
    STORE.refresh(rd / "events.jsonl")
    many = cfg["run_type"] == "base" and bool(cfg["map_pool"])
    mc = shown_map(cfg, slug) if many else cfg
    md, M = (rd / "maps" / mc["_slug"], STORE.maps.get(mc["_slug"]) or Store()) if many else (rd, STORE)
    status = read_json(rd / "status.json")
    best = read_json(md / "best.json")
    now = time.time()
    train_alive = alive() and PROC["kind"] == "train"
    fresh = status.get("state") == "running" and now - status.get("heartbeat", 0) < 150
    running = train_alive or fresh
    playing = alive() and PROC["kind"] == "play"
    benching = alive() and PROC["kind"] in ("bench", "transfer", "diagnose")
    if running:
        state, reason = "running", ""
    elif playing:
        state, reason = "playing", "champion is driving"
    elif benching:
        state, reason = "benchmarking", ({"bench": "testing car counts", "diagnose": "PPO diagnosis trials"}.get(PROC["kind"], "transfer test")) + " (see the log)"
    elif status.get("state") == "running":
        state, reason = "stopped", "stopped unexpectedly"
    else:
        state, reason = status.get("state", "idle"), status.get("reason", "")

    S = STORE
    last20 = [lp[1] / 1000.0 for lp in M.laps[-20:]]
    sess_end = now if running else (S.last_t or now)
    upd = S.upds[-1] if S.upds else {}
    log_path = rd / "train.log"
    try:
        log = _tail(log_path, 200)
    except OSError:
        log = []
    return {
        "config": {**cfg, "github_token": "********" if cfg.get("github_token") else ""},
        "state": state, "reason": reason,
        "can_play": champion_path(mc).exists(),
        "pb_ms": mc["pb_seconds"] * 1000 if mc["pb_seconds"] else None,
        "champion_ms": best.get("champion_ms"), "first_test_ms": best.get("first_test_ms"),
        "laps_total": S.n_all, "mid_laps": S.n_mid,
        "session_laps": S.n_all - S.sess_lap0,
        "session_min": round((sess_end - S.sess_t0) / 60, 1) if S.sess_t0 else 0,
        "finished_pct": M.finish_rate(),
        "recent_avg": sum(last20) / len(last20) if last20 else None,
        "best_lap": M.best / 1000.0 if M.best else None,
        "next_test_in": max(0, cfg["test_every_laps"] - S.since_test),
        # same rule as the trainers (common.full_lap_done): a champion, or a finished FULL lap in this run's events
        "tests_wait": not (best.get("champion_ms") or M.full),
        "hit_ramp": read_json(md / "hit_ramp.json") or None,
        "notice": S.notice, "run_warnings": list(cfgmod.RUN_WARNINGS) + _lap_limit_warn(mc, md),
        "runs": runs_cached(), "run_folder": rd.name,
        "tests_total": len(S.tests), "promotions": sum(1 for t in S.tests if t["promoted"]),
        "learn": {k: upd.get(k) for k in ("aux", "sil", "sil_act", "sil_n")},
        "updates": upd.get("u", 0), "steps": upd.get("steps", 0), "speed": upd.get("speed"),
        # the last 2000 finished full laps: [lap number, s, no-random lap, event time] (the page draws at most these)
        "laps": [[lp[0], round(lp[1] / 1000.0, 3), lp[2], round(lp[3], 1)] for lp in M.laps],
        "glaps": M.glaps[-1000:], "marks": map_marks(md),
        "tests": [{"lap_n": t["lap_n"], "ms": t["ms"], "champ_ms": t["champ_ms"], "t": t.get("t"),
                   "promoted": t["promoted"], "rolled_back": t["rolled_back"]} for t in M.tests[-400:]],
        "v": downsample([[i + 1, u["v"]] for i, u in enumerate(S.upds)]),
        "vl": downsample([[i + 1, u["vl"]] for i, u in enumerate(S.upds)]),
        "log": log,
        "rb": {k: sum(r.get(k, 0.0) for r in S.rbs[-5:]) / max(1, len(S.rbs[-5:]))
               for k in sorted({k for r in S.rbs[-5:] for k in r})},
        "ends": M.ends[-1500:], "track": track_outline(md), "linesight": cfgmod.LINESIGHT,
        "run_preset": read_json(rd / "rewards.json").get("preset"), "own_line": read_json(md / "own_line.json"), "targets": M.targets[-300:],
        "weights": [{"k": k, "default": d, "label": l, "hint": h} for k, (d, l, h) in cfgmod.WEIGHTS.items()],
        "defaults": {**cfgmod.DEFAULTS, "github_token": ""},
        "best_run": read_json(md / "best_run.json") or None,
        # the two TICK input files of the "Best inputs" card (text is fetched lazily from /api/inputs)
        "inputs": {
            "best_ms": read_json(md / "best_run.json").get("ms"), "champ_ms": best.get("champion_ms"),
            "has_best": (md / INPUT_FILES["best"]).is_file(), "has_champ": (md / INPUT_FILES["champion"]).is_file()},
        "last_play": read_json(md / "play_result.json") or None,
        "prof": S.prof, "bench": read_json(rd / "bench.json") or None,
        "sections": safe(section_rows, md),
        "maps": map_rows(cfg, rd) if many else None,
        "shown": {"slug": mc["_slug"], "name": map_name(mc["map"])} if many else None,
        "transfers": list(read_json(rd / "transfers.json").values()) if cfg["run_type"] == "base" else None,
        "base": read_json(rd / "base.json") or None,
    }


# --- Discord updates (webhook: no bot needed) --------------------------------------------------------
def _fmt(ms):
    return "–" if ms is None else f"{ms / 1000:.3f} s"


def discord_post(url, embed):
    import urllib.request
    data = json.dumps({"username": "Trackmania AI", "embeds": [embed]}).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json", "User-Agent": "tm_ai-dashboard/1.0"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.status


def discord_embed(st, title, color):
    c = st["config"]
    foot = {"color": color, "footer": {"text": "state: " + st["state"] + (f" ({st['reason']})" if st.get("reason") else "")},
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    general = [("Laps", f"{st['session_laps']:,} this session · {st['laps_total']:,} total", True),
               ("Speed", f"{st['speed']:.0f}x real time" if st.get("speed") else "–", True),
               ("Session", f"{st['session_min']:.0f} min · {st.get('steps', 0):,} steps", True)]
    fields = lambda f: [{"name": n, "value": v, "inline": i} for n, v, i in f]
    if st.get("maps"):                                   # one AI for every map: a line per map, nothing mixed over maps
        rows = [f"**{r['name']}** · " + (_fmt(r["champ"] * 1000) + (f" ({r['champ'] - r['pb']:+.3f})" if r["pb"] else "")
                                         if r["champ"] else "no champion yet")
                + (f" · {r['fin']}% finish" if r["fin"] is not None else "") for r in st["maps"]]
        rows = rows[:30] + ([f"and {len(rows) - 30} more maps"] if len(rows) > 30 else [])       # Discord: 4096 characters
        return {"title": title, "fields": fields(general), **foot,
                "description": f"One AI for {len(st['maps'])} maps · `{st['run_folder']}` · {c['envs']} cars\n"
                               "Champion (gap to the record) · laps finished from the start\n\n" + "\n".join(rows)}
    pb, ch = st.get("pb_ms"), st.get("champion_ms")
    vs = ""
    if ch and pb:
        d = (ch - pb) / 1000
        vs = f"  ({'+' if d >= 0 else ''}{d:.3f} vs PB)"
    last = st["tests"][-1] if st.get("tests") else None
    last_txt = "–" if not last else (_fmt(last["ms"]) if last["ms"] else "no finish") + (" (new champion)" if last.get("promoted") else "")
    br = st.get("best_run") or {}
    f = [("Champion", _fmt(ch) + vs, False),
         ("Your PB", _fmt(pb), True),
         ("Fastest run saved", _fmt(br.get("ms")), True),
         ("Best training lap", f"{st['best_lap']:.3f} s" if st.get("best_lap") else "–", True),
         ("Recent average", f"{st['recent_avg']:.3f} s" if st.get("recent_avg") else "–", True),
         ("Full laps finished", f"{st['finished_pct']}%" if st.get("finished_pct") is not None else "–", True),
         ("Last champion test", last_txt, True), *general]
    return {"title": title, "fields": fields(f), **foot,
            "description": f"**{map_name(c['map'])}** · run `{c['run']}` · {c.get('algo', 'ppo').upper()} · {c['envs']} cars"}


def new_champions(st, seen):
    """[(map, s)] of the champions that got faster since the last call; seen = {(run, map): s} is updated. A run seen for
    the first time (dashboard just started, other run chosen) only sets the times to beat."""
    run, out = st["run_folder"], []
    rows = [(r["name"], r["champ"]) for r in st["maps"]] if st.get("maps") else \
        [(map_name(st["config"]["map"]), (st.get("champion_ms") or 0) / 1000)]
    for name, s in rows:
        old = seen.get((run, name))
        if s and old is not None and (not old or s < old):
            out.append((name, s))
        seen[run, name] = s or old or 0
    return out


def discord_loop():
    last_post, last_state, seen, new = 0.0, None, {}, {}
    while True:
        time.sleep(20)
        try:
            cfg = cfgmod.load()
            url = cfg.get("discord_webhook", "").strip()
            if not url:
                continue
            st = build_state()
            state = st["state"]
            new.update(new_champions(st, seen))
            # several maps: new champions come often at first, so at most one message per 5 minutes with all of them
            if new and (not st["maps"] or time.time() - last_post >= 300):
                names = ", ".join(f"{n} {s:.3f} s" if st["maps"] else f"{s:.3f} s" for n, s in new.items())
                discord_post(url, discord_embed(st, f"🏁 New champion: {names}"[:250], 0x39C46A))
                last_post = time.time()
                new.clear()
            if last_state == "running" and state != "running":
                discord_post(url, discord_embed(st, "⏹ Training stopped", 0xE5484D if "crash" in st.get("reason", "")
                                                or "unexpected" in st.get("reason", "") else 0x8B93A0))
            elif state == "running" and time.time() - last_post >= max(1, cfg.get("discord_every_min", 15)) * 60:
                discord_post(url, discord_embed(st, "📊 Training update", 0x3B8BEA))
                last_post = time.time()
            last_state = state
        except Exception:
            pass


def pid_alive(pid):
    if not pid:
        return False
    try:
        import psutil
        return psutil.pid_exists(int(pid))
    except ImportError:
        pass
    if sys.platform == "win32":              # (os.kill would terminate the process on Windows)
        r = subprocess.run(["tasklist", "/FI", f"PID eq {int(pid)}"], capture_output=True, text=True)
        return str(int(pid)) in r.stdout
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def kill_pid(pid):
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(int(pid))], capture_output=True)
        else:
            os.kill(int(pid), 15)
    except Exception:
        pass


def frozen_guard():
    """Training that froze is restarted from its last checkpoint: the trainer marks status.json "froze" itself
    (its freeze guard), or its heartbeat stops for 150 s. Also for runs this dashboard did not start (the pid comes
    from status.json), and for training that crashed (an error after it had started)."""
    restarts = []
    while True:
        time.sleep(15)
        try:
            if alive() and PROC["kind"] != "train":
                continue
            cfg = cfgmod.load()
            rd = PROC["rd"] if alive() else cfgmod.run_dir(cfg)
            st = read_json(rd / "status.json")
            now = time.time()
            if (rd / "STOP").exists() or (alive() and now - PROC.get("t0", 0) < 180):
                continue
            hb, pid = st.get("heartbeat", now), st.get("pid")
            froze = st.get("state") == "froze" and now - hb < 600
            stale = st.get("state") == "running" and 150 < now - hb < 1800 and (alive() or pid_alive(pid))
            why = str(st.get("reason", ""))
            crashed = st.get("state") == "stopped" and why.startswith("crashed") and now - hb < 600 and not alive()
            if crashed and now - hb < 300 and pid_alive(pid):    # still writing its driving memory (IQN, up to 2 GB)
                continue
            if not (froze or stale or crashed):
                continue
            restarts[:] = [t for t in restarts if now - t < 3600] + [now]
            with open(rd / "train.log", "a", encoding="utf-8") as f:
                f.write(time.strftime("%H:%M:%S ") + (f"Training {why}; restarting from the last checkpoint.\n" if crashed else
                        ("Training froze; " if froze else "Training froze for 150 s; ")
                        + "restarting from the last checkpoint (stacks in hang.txt).\n"))
            if alive():
                kill_proc()
            elif pid_alive(pid) and pid != os.getpid():
                kill_pid(pid)
            st["state"], st["reason"] = "stopped", "restarted after: " + (why or "froze")
            (rd / "status.json").write_text(json.dumps(st), encoding="utf-8")
            time.sleep(5)
            if rd != cfgmod.run_dir(cfg):
                with open(rd / "train.log", "a", encoding="utf-8") as f:
                    f.write(time.strftime("%H:%M:%S ") + "Settings name another run now: not restarting this one.\n")
            elif len(restarts) <= 5:
                start("train", ["--new"])          # the same run again: never the "trained run exists" question
            else:
                with open(rd / "train.log", "a", encoding="utf-8") as f:
                    f.write(time.strftime("%H:%M:%S ") + "Froze more than 5 times in an hour: not restarting.\n")
        except Exception:
            pass


INPUT_FILES = {"best": "best_run.txt", "champion": "champion.txt"}     # the only files /api/inputs serves


def input_text(run, which, slug=""):
    """(code, body): the TICK input text of the fastest saved lap or the champion, from one run folder only (one AI for
    every map: slug = one of its maps)."""
    if which not in INPUT_FILES:
        return 400, "which must be best or champion"
    cfg = cfgmod.load()
    if slug and cfg["run_type"] == "base":
        if slug not in [cfgmod.map_slug(e["map"]) for e in cfg["map_pool"]]:          # never a path from the page
            return 404, "no such map"
        f = cfgmod.run_dir(cfg) / "maps" / slug / INPUT_FILES[which]
        return (200, f.read_bytes()) if f.is_file() else (404, f"no {INPUT_FILES[which]} yet")
    if run:
        rd = cfgmod.find_run(run)                    # runs/<folder> by run name (never a path from the page)
    else:
        rd = None if cfg["run_type"] == "base" else cfgmod.run_dir(cfg)
    if rd is None or not Path(rd).is_dir():
        return 404, "no such run (or a base run: no inputs here)"
    rd = Path(rd).resolve()
    if rd.parent != (ROOT / "runs").resolve():
        return 404, "no such run"
    f = rd / INPUT_FILES[which]
    if not f.is_file():
        return 404, f"no {INPUT_FILES[which]} yet"
    return 200, f.read_bytes()


def champion_path(cfg):
    rd = cfgmod.run_dir(cfg)
    if cfg["run_type"] == "base":
        rd = rd / "maps" / cfgmod.map_slug((cfgmod.play_entry(cfg) or {"map": "-"})["map"])
    return rd / ("champion.pt" if cfg["algo"] in ("iqn", "iqn2") else "champion.zip")


def start(kind, extra=(), slug=None):
    cfg = cfgmod.load()
    if kind == "play" and slug and cfg["run_type"] == "base":        # the map the page shows
        cfg = shown_map(cfg, slug)
        extra = ["--map", cfg["map"]]
    if alive():
        return 409, "Something is already running."
    base = cfg["run_type"] == "base"
    if kind == "hub":
        pass
    elif base and cfgmod.base_conflict(cfg):
        return 400, cfgmod.base_conflict(cfg)
    elif not base and not cfg["map"]:
        return 400, "Set the map path in Settings first."
    if kind == "play" and not champion_path(cfg).exists():
        return 400, "No champion yet."
    if kind == "hub":
        rd = cfgmod.ROOT / "runs" / "_hub"
        rd.mkdir(parents=True, exist_ok=True)
        logf = open(rd / "hub.log", "a", encoding="utf-8")
        PROC["p"] = subprocess.Popen([sys.executable, "-u", "tm_ai.py", "hub", *extra], cwd=str(ROOT), stdout=logf,
                                     stderr=subprocess.STDOUT)
        PROC["kind"], PROC["t0"] = kind, time.time()
        return 200, "started - see the Hub tab's log"
    if kind == "transfer" and not (cfgmod.base_dir(cfg["base_name"])
                                   / ("latest.pt" if cfg["algo"] == "iqn" else "latest.zip")).exists():
        return 400, f"Base '{cfg['base_name']}' has no model yet."
    rd = cfgmod.run_dir(cfg)
    logf = open(rd / "train.log", "a", encoding="utf-8")
    cmd = {"train": "train", "bench": "bench", "transfer": "transfer", "hub": "hub", "diagnose": "diagnose"}.get(kind, "drive")
    PROC["p"] = subprocess.Popen([sys.executable, "-u", "tm_ai.py", cmd, *extra],
                                 cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT)
    PROC["kind"], PROC["t0"], PROC["rd"] = kind, time.time(), rd
    return 200, "ok"


def stop():
    rd = PROC["rd"] if alive() and PROC["kind"] == "train" else cfgmod.run_dir(cfgmod.load())
    if PROC["kind"] in ("play", "bench", "transfer", "hub", "diagnose") or not (alive() or read_json(rd / "status.json").get("state") == "running"):
        kill_proc()
        return
    (rd / "STOP").write_text("stop")                       # graceful: saves the model first
    # hard stop if it hangs - only THIS process: a training started later must never be killed by this timer
    # 300 s: after the last save IQN writes its driving memory (replay.bin, up to 2 GB; slow on a hard disk)
    if PROC["p"] is not None:                              # None = this dashboard didn't start it
        threading.Timer(300, kill_proc, args=(PROC["p"],)).start()


def open_folder(path):
    try:
        if sys.platform == "win32":
            os.startfile(str(path))
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])
    except OSError:
        pass


# big parts of /api/state are left out when the page says it already has them (?have=key:hash,...)
HEAVY = ("laps", "glaps", "ends", "track", "tests", "v", "vl", "log", "targets", "weights", "defaults", "runs", "marks", "sections")


def state_delta(st, path):
    q = (parse_qs(urlsplit(path).query).get("have") or [""])[0]
    have = dict(x.split(":", 1) for x in q.split(",") if ":" in x)
    hs = {}
    for k in HEAVY:
        if k in st:
            hs[k] = hashlib.md5(json.dumps(st[k]).encode()).hexdigest()[:12]
            if have.get(k) == hs[k]:
                del st[k]
    st["_h"] = hs
    return st


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        if len(data) > 2048 and "gzip" in (self.headers.get("Accept-Encoding") or ""):
            data = gzip.compress(data, 5)
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        """Only this PC's own dashboard page: another website's Origin or Host is refused."""
        host, origin = self.headers.get("Host", ""), self.headers.get("Origin")
        return urlsplit("//" + host).hostname in ("127.0.0.1", "localhost") and origin in (None, "http://" + host)

    def query(self, key):
        return (parse_qs(urlsplit(self.path).query).get(key) or [""])[0]

    def do_GET(self):
        if not self.local():
            return self.send(403, "{}")
        if self.path in ("/", "/index.html"):
            self.send(200, (ROOT / "dashboard.html").read_bytes(), "text/html")
        elif self.path.startswith("/api/state"):
            self.send(200, json.dumps(state_delta(build_state(self.query("map")), self.path)))
        elif self.path.startswith("/api/hub"):
            self.send(200, json.dumps(hub_state("refresh=1" in self.path)))
        elif self.path.startswith("/api/inputs"):
            code, body = input_text(self.query("run"), self.query("which"), self.query("map"))
            if code == 200:
                self.send(200, body, "text/plain")
            else:
                self.send(code, json.dumps({"message": body}))
        else:
            self.send(404, "{}")

    def do_POST(self):
        if not self.local():
            return self.send(403, "{}")
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            body = {}
        code, msg = 200, "ok"
        if self.path == "/api/config":
            if body.get("github_token") == "********":       # masked in the page: keep the saved token
                body["github_token"] = cfgmod.load().get("github_token", "")
            merged = cfgmod.load()                            # merge: a partial save never resets other settings
            merged.update({k: v for k, v in body.items() if k in cfgmod.DEFAULTS})
            cfgmod.save(merged)
        elif self.path == "/api/start":
            cfg = cfgmod.load()
            others = [] if body.get("new") or alive() else safe(cfgmod.start_conflict, cfg)
            if others:                                   # never start a trained map from scratch by accident
                self.send(409, json.dumps({"message": "A trained run for this map exists", "choice": others,
                                           "run": cfg["run"], "warm": cfgmod.warm_name(cfg)}))
                return
            code, msg = start("train", ["--new"] if body.get("new") else [])
        elif self.path == "/api/hub/import":
            pid = "".join(c for c in str(body.get("id") or "") if c.isalnum() or c == "-")
            name = "".join(c for c in str(body.get("name") or pid) if c.isalnum() or c in "-_")
            code, msg = (400, "no pack id") if not pid else start(
                "hub", ["import", pid, "--as", name] + (["--base"] if body.get("base") else []))
        elif self.path == "/api/hub/verify_pending":
            code, msg = start("hub", ["verify-pending"])
        elif self.path == "/api/transfer":
            m = str(body.get("map") or "").strip().strip('"')
            if not m:
                code, msg = 400, "Give the path of a map that is not in the pool."
            else:
                code, msg = start("transfer", ["--map", m] + (["--pb", str(body["pb"])] if body.get("pb") else []))
        elif self.path == "/api/bench":
            code, msg = start("bench")
        elif self.path == "/api/diagnose":
            code, msg = start("diagnose")
        elif self.path == "/api/play":
            code, msg = start("play", slug=body.get("map"))
        elif self.path == "/api/stop":
            stop()
        elif self.path == "/api/discord_test":
            url = cfgmod.load().get("discord_webhook", "").strip()
            if not url:
                code, msg = 400, "Save a Discord webhook URL in Settings first."
            else:
                try:
                    discord_post(url, discord_embed(build_state(), "✅ Test message from your Trackmania AI", 0x3B8BEA))
                    msg = "Sent - check your Discord channel."
                except Exception as e:
                    code, msg = 502, f"Discord refused it: {str(e)[:120]}"
        elif self.path == "/api/open":
            open_folder(cfgmod.run_dir(cfgmod.load()))
        else:
            code, msg = 404, "unknown"
        self.send(code, json.dumps({"message": msg}))


def open_window(url):
    """Own lightweight window (pywebview: WebView2 on Windows) if installed. Returns False -> use the browser.
    Closing the window never stops training: it runs in its own process, and this server keeps running."""
    try:
        import webview
    except ImportError:
        print("pywebview is not installed (pip install pywebview): opening the dashboard in the browser.")
        return False
    try:
        webview.create_window("Trackmania AI", url, width=1440, height=920, background_color="#0e1013")
        webview.start()                                  # blocks until the window is closed
    except Exception as e:
        print(f"Could not open the dashboard window ({str(e)[:100]}): opening the browser.")
        return False
    print("Dashboard window closed. Training (if running) keeps going; this server keeps watching it.")
    print(f"Reopen {url} in a browser, or press Ctrl+C here to quit the dashboard.")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--window", action="store_true", help="open in its own window (pywebview) instead of the browser")
    args = ap.parse_args()
    port = args.port
    url = f"http://127.0.0.1:{port}"
    ThreadingHTTPServer.allow_reuse_address = os.name != "nt"    # Windows: True lets two dashboards share the port
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError:
        print(f"The dashboard is already running: opening {url}. To restart it, close its black window first.")
        if not (args.window and open_window(url)):
            webbrowser.open(url)
        sys.exit(0)
    print("Trackmania AI dashboard:", url, "(Ctrl+C to quit)")
    threading.Thread(target=frozen_guard, daemon=True).start()
    import common                                        # up to 20 s wait, so in its own thread
    threading.Thread(target=common.ensure_tick_services, daemon=True).start()
    threading.Thread(target=discord_loop, daemon=True).start()
    if args.window:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        if not open_window(url):
            webbrowser.open(url)
        try:
            while True:                                  # keep serving (and guarding training) after the window
                time.sleep(3600)
        except KeyboardInterrupt:
            pass
    else:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
