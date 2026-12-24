"""Run timeline, view only (stdlib + numpy, no torch): how a run's no-random laps, tests and value numbers moved per
N minutes, per resume segment. Judge runs by the no-random median, not by the champion alone.

    python tm_ai.py timeline <run> [<run> ...] [--every 20] [--runs-dir DIR]  -> printed + runs/_timeline.txt
    report(names, every_min=20, runs_dir=None) -> text;  load_run(run_dir, every_s) -> dict
"""
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MIN_LAPS = 5                    # buckets with fewer finished laps don't count for "best 20-min median"
HOURS = (1, 2, 3)
SKIP_KEYS = ("run", "resume")   # + _-prefixed and discord / token / webhook / key / secret settings


def _key(name):
    return "".join(c for c in str(name).lower() if c.isalnum())


def find_dir(runs_dir, name):
    """runs_dir/<name>, else a folder whose name differs only in spaces / - / _ / case, else one AI for every map
    (runs_dir/_base/<name>); None if missing."""
    for root in (Path(runs_dir), Path(runs_dir) / "_base"):
        if (root / name).is_dir():
            return root / name
        if root.is_dir():
            for c in sorted(root.iterdir()):
                if c.is_dir() and _key(c.name) == _key(name):
                    return c
    return None


def _skip(k):
    lk = k.lower()
    return k.startswith("_") or k in SKIP_KEYS or any(s in lk for s in ("discord", "token", "webhook", "secret"))


def _new_bucket():
    return {"nr": [], "nr_n": 0, "full": [], "full_n": 0, "tests": [], "v": [], "vl": [], "steps": None,
            "promoted": False, "kick": False, "blow": False}


def _blowups(log, t_first):
    """Times (epoch s) of 'learning blew up' lines in train.log. The log only has HH:MM:SS: dates start at the
    first event's local date and roll over whenever the clock goes backwards."""
    out = []
    if not log.exists() or t_first is None:
        return out
    day = time.mktime(time.localtime(t_first)[:3] + (0, 0, 0, 0, 0, -1))
    prev = -1
    try:
        with open(log, encoding="utf-8", errors="replace") as f:
            for line in f:
                hms = line[:8]
                if len(hms) < 8 or hms[2] != ":" or hms[5] != ":":
                    continue
                try:
                    s = int(hms[:2]) * 3600 + int(hms[3:5]) * 60 + int(hms[6:8])
                except ValueError:
                    continue
                if s < prev:
                    day += 86400
                prev = s
                if "blew up" in line:
                    out.append(day + s)
    except OSError:
        pass
    return out


def load_run(d, every_s=1200, slug=None):
    """Stream events.jsonl into resume segments of time buckets. Returns {name, champ_ms, map, segs: [{cfg, t0, t_end,
    buckets: {i: bucket}}], greedy (bool: the run has no-random laps)}. slug: only this map's laps and tests (one AI for
    every map: times of different maps don't mix)."""
    d = Path(d)
    run = {"name": d.name, "slug": slug or "", "champ_ms": None, "map": slug or "", "segs": [], "greedy": False, "missing": False}
    md, mine = d / "maps" / slug if slug else d, f'"map": {json.dumps(slug)}'
    try:
        run["champ_ms"] = json.loads((md / "best.json").read_text(encoding="utf-8")).get("champion_ms")
    except (OSError, ValueError, AttributeError):
        pass
    p = d / "events.jsonl"
    if not p.exists():
        run["missing"] = True
        return run
    seg, t_first = None, None
    with open(p, encoding="utf-8", errors="replace") as f:
        for line in f:
            if '"k": "rb"' in line or '"k": "prof"' in line:      # big + not needed
                continue
            if slug and '"map": "' in line and mine not in line and '"k": "start"' not in line:
                continue
            try:
                e = json.loads(line)
            except ValueError:
                continue
            k, t = e.get("k"), e.get("t")
            if not isinstance(t, (int, float)):
                continue
            if t_first is None:
                t_first = t
            if k == "start" or seg is None:
                seg = {"cfg": (e.get("cfg") or {}) if k == "start" else {}, "t0": t, "t_end": t, "buckets": {}}
                run["segs"].append(seg)
                if k == "start":
                    continue
            seg["t_end"] = max(seg["t_end"], t)
            b = seg["buckets"].setdefault(int((t - seg["t0"]) // every_s), _new_bucket())
            if k == "lap":
                if e.get("pool") or e.get("mid", 0) or e.get("search"):
                    continue                                        # from the spawn only (mid 0 when the key exists)
                ms = e.get("ms")
                if e.get("greedy"):
                    run["greedy"] = True
                    b["nr_n"] += 1
                    if ms:
                        b["nr"].append(ms / 1000.0)
                b["full_n"] += 1
                if ms:
                    b["full"].append(ms / 1000.0)
            elif k == "test":
                if e.get("ms"):
                    b["tests"].append(e["ms"] / 1000.0)
                if e.get("promoted"):
                    b["promoted"] = True
            elif k == "upd":
                for f_ in ("v", "vl"):
                    if isinstance(e.get(f_), (int, float)):
                        b[f_].append(float(e[f_]))
                if isinstance(e.get("steps"), (int, float)):
                    b["steps"] = e["steps"]
            elif k == "kick":
                b["kick"] = True
    for s in run["segs"]:
        if s["cfg"].get("map") and not run["map"]:
            run["map"] = os.path.basename(str(s["cfg"]["map"])).replace(".Map.Gbx", "")
    for tb in _blowups(d / "train.log", t_first):
        for s in run["segs"]:
            if s["t0"] <= tb <= s["t_end"] + every_s:
                s["buckets"].setdefault(int((tb - s["t0"]) // every_s), _new_bucket())["blow"] = True
    return run


def _laps(run, b):
    """(finished lap times, total laps) of the bucket: no-random laps if the run has them, else all full laps."""
    return (b["nr"], b["nr_n"]) if run["greedy"] else (b["full"], b["full_n"])


def _f(x, nd=2, w=7):
    return f"{x:{w}.{nd}f}" if x is not None else " " * (w - 1) + "-"


def cfg_diff(cfgs):
    """{key: [value per run]} for the settings that differ between the start configs (secrets / run name skipped)."""
    keys = sorted({k for c in cfgs for k in c if not _skip(k)})
    out = {}
    for k in keys:
        vals = [json.dumps(c.get(k), sort_keys=True) if k in c else "(none)" for c in cfgs]
        if len(set(vals)) > 1:
            out[k] = vals
    return out


def _short(v, n=40):
    return v if len(v) <= n else v[:n - 3] + "..."


def rows(run, every_s):
    """One dict per bucket in time order: seg, elapsed (s, in the segment), cum0/cum1 (s, incl. earlier segments)."""
    out, cum = [], 0.0
    for si, s in enumerate(run["segs"]):
        dur = s["t_end"] - s["t0"]
        for i in sorted(s["buckets"]):
            b = s["buckets"][i]
            lo, hi = i * every_s, min((i + 1) * every_s, max(dur, i * every_s + 1))
            fin, tot = _laps(run, b)
            a = np.array(fin) if fin else None
            out.append({"seg": si, "i": i, "end": hi, "cum0": cum + lo, "cum1": cum + hi,
                        "steps": b["steps"], "fin": len(fin), "tot": tot,
                        "med": float(np.median(a)) if a is not None else None,
                        "p10": float(np.percentile(a, 10)) if a is not None else None,
                        "best": float(a.min()) if a is not None else None,
                        "tbest": min(b["tests"]) if b["tests"] else None,
                        "tmed": float(np.median(b["tests"])) if b["tests"] else None,
                        "v": float(np.mean(b["v"])) if b["v"] else None,
                        "vl": float(np.mean(b["vl"])) if b["vl"] else None,
                        "marks": ("C" if b["promoted"] else "") + ("K" if b["kick"] else "") + ("B" if b["blow"] else "")})
        cum += max(dur, 0.0)
    return out


def summary(run, every_s):
    rs = rows(run, every_s)
    at = []
    for h in HOURS:
        x = h * 3600
        hit = [r for r in rs if r["cum0"] < x <= r["cum1"]]
        at.append(hit[0]["med"] if hit else None)
    good = [r for r in rs if r["fin"] >= MIN_LAPS and r["med"] is not None]
    best = min(good, key=lambda r: r["med"]) if good else None
    return at, best


def _hm(s):
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}"


def report(names, every_min=20, runs_dir=None):
    every_s = max(60, int(every_min * 60))
    runs_dir = Path(runs_dir) if runs_dir else ROOT / "runs"
    runs = []
    for n in names:
        d = find_dir(runs_dir, n)
        maps = sorted(x.name for x in (d / "maps").iterdir() if x.is_dir()) if d and (d / "maps").is_dir() else [None]
        runs += [load_run(d, every_s, m) for m in maps] if d else [{"name": n, "missing": True, "segs": [], "champ_ms": None,
                                                                    "map": "", "greedy": False}]
    ok = [r for r in runs if r["segs"]]
    diff = cfg_diff([r["segs"][0]["cfg"] for r in ok]) if len(ok) > 1 else {}
    L = [f"Run timeline: one row per {every_min:g} min of each resume segment. 'no-random' = laps without random "
         "actions from the spawn (runs without them: all full laps). Marks: C new champion, K plateau kick, B blow-up."]
    for r in runs:
        L.append("")
        if not r["segs"]:
            L.append(f"=== {r['name']}: no events.jsonl" + (" (run folder not found)" if r["missing"] else ""))
            continue
        ch = f"{r['champ_ms'] / 1000:.3f} s" if r.get("champ_ms") else "none"
        L.append(f"=== {r['name']}   map: {r['map'] or '?'}   champion: {ch}"
                 + ("" if r["greedy"] else "   (no no-random laps: all full laps)"))
        if diff:
            j = ok.index(r)
            L.append("  settings that differ: " + ", ".join(f"{k}={_short(v[j])}" for k, v in diff.items()))
        L.append(f"  {'seg':>3} {'elapsed':>7} {'steps M':>7} {'fin/tot':>9} {'median':>7} {'p10':>7} {'best':>7} |"
                 f" {'test best':>9} {'test med':>8} | {'v':>7} {'v loss':>7} | marks")
        heads = {}
        for si, s in enumerate(r["segs"]):
            note = ""
            if si > 0:
                ch_ = cfg_diff([r["segs"][si - 1]["cfg"], s["cfg"]])
                note = ", ".join(f"{k} {_short(v[0], 20)} -> {_short(v[1], 20)}" for k, v in ch_.items())
            heads[si] = (f"  -- {'start' if si == 0 else 'resume'} {si + 1} "
                         f"({time.strftime('%Y-%m-%d %H:%M', time.localtime(s['t0']))})" + (f": {note}" if note else ""))
        cur = None
        for row in rows(r, every_s):
            if row["seg"] != cur:
                L.append(heads[row["seg"]])
            cur = row["seg"]
            steps = f"{row['steps'] / 1e6:7.2f}" if row["steps"] is not None else "      -"
            L.append(f"  {row['seg'] + 1:>3} {_hm(row['end']):>7} {steps} {str(row['fin']) + '/' + str(row['tot']):>9}"
                     f" {_f(row['med'])} {_f(row['p10'])} {_f(row['best'])} | {_f(row['tbest'], 2, 9)}"
                     f" {_f(row['tmed'], 2, 8)} | {_f(row['v'], 2)} {_f(row['vl'], 3)} | {row['marks']}")
    L.append("")
    L.append("Comparison (elapsed incl. all resume segments):")
    for r in ok:
        at, best = summary(r, every_s)
        hs = "  ".join(f"{h}h {_f(m).strip()}" for h, m in zip(HOURS, at))
        bs = (f"{best['med']:.2f} s (segment {best['seg'] + 1}, at {_hm(best['end'])})" if best else "-")
        L.append(f"  {(r['name'] + ' ' + r['slug']).strip():<14} no-random median at {hs}   best {every_min:g}-min median: {bs}")
    return "\n".join(L) + "\n"


def write_report(names, every_min=20, runs_dir=None):
    text = report(names, every_min, runs_dir)
    out = (Path(runs_dir) if runs_dir else ROOT / "runs") / "_timeline.txt"
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    except OSError:
        pass
    return text
