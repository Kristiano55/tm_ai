"""Loss map: where the AI loses time to the PB, view only (numpy only, no torch).

Traces (runs/<run>/*_trace.npy) are [N, 5]: x, y, z, time in ticks of 10 ms, checkpoint index reached; one sample
per 50 ms. pb_trace = human PB, champ_trace = champion test lap, best_trace = fastest training lap.
    loss_map(run_dir, which="champ") -> dict or None;  write_report(run_dir) -> lossmap.txt + lossmap.json
"""
import json
import os
from pathlib import Path

import numpy as np

GRID = 50.0           # metres per grid step
ENTRY_KMH = 8.0       # AI this much slower at the zone start -> "entry speed"
LINE_M = 6.0          # max offset above this -> "line"
LOOKBACK = 300.0      # metres looked back for "line, then speed"


def _load(path):
    try:
        a = np.load(path)
        if a.ndim != 2 or a.shape[1] < 5 or len(a) < 4:
            return None
        return a.astype(np.float64)
    except (OSError, ValueError):
        return None


def _speed(tr):
    d = np.linalg.norm(np.diff(tr[:, :3], axis=0), axis=1)
    dt = np.maximum(np.diff(tr[:, 3]) * 0.01, 1e-3)
    v = d / dt * 3.6
    return np.concatenate([v[:1], v])


def _splits(tr, ncp):
    out = []
    for c in range(1, ncp + 1):
        idx = np.nonzero(tr[:, 4] >= c)[0]
        out.append(float(tr[idx[0], 3] * 10) if len(idx) else None)
    return out


def _project(pb, ai):
    """Nearest PB sample for each AI sample in a moving window j-5 .. j+60 -> PB index, distance, running max."""
    j, idx, dist = 0, np.zeros(len(ai), int), np.zeros(len(ai))
    for i, p in enumerate(ai[:, :3]):
        lo, hi = max(0, j - 5), min(len(pb), j + 61)
        d = np.linalg.norm(pb[lo:hi, :3] - p, axis=1)
        k = int(np.argmin(d))
        j = max(j, lo + k)
        idx[i], dist[i] = lo + k, d[k]
    return idx, dist


def _interp(s, y, grid):
    s = np.asarray(s)
    keep = np.concatenate([[True], np.diff(s) > 1e-6])   # strictly increasing for np.interp
    return np.interp(grid, s[keep], np.asarray(y)[keep])


def loss_map(run_dir, which="champ"):
    try:
        return _loss_map(Path(run_dir), which)
    except Exception:
        return None


def _loss_map(rd, which):
    pb, ai = _load(rd / "pb_trace.npy"), _load(rd / f"{which}_trace.npy")
    if pb is None or ai is None:
        return None
    ncp = int(pb[:, 4].max())
    ps, as_ = _splits(pb, ncp), _splits(ai, ncp)
    sectors, prev_p, prev_a = [], 0.0, 0.0
    for c in range(ncp):
        p, a = ps[c], as_[c]
        if p is None or a is None:
            sectors.append({"sector": c + 1, "pb_ms": None if p is None else p - prev_p, "ai_ms": None, "delta_ms": None})
            break
        sectors.append({"sector": c + 1, "pb_ms": p - prev_p, "ai_ms": a - prev_a, "delta_ms": (a - prev_a) - (p - prev_p)})
        prev_p, prev_a = p, a
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pb[:, :3], axis=0), axis=1))])
    idx, off = _project(pb, ai)
    s = np.maximum.accumulate(arc[idx])
    grid = np.arange(0.0, min(s[-1], arc[-1]) + 1e-6, GRID)
    if len(grid) < 3:
        return None
    pt, at = _interp(arc, pb[:, 3] * 10, grid), _interp(s, ai[:, 3] * 10, grid)
    delta = at - pt - (at[0] - pt[0])
    pv, av = _interp(arc, _speed(pb), grid), _interp(s, _speed(ai), grid)
    offg, dyg = _interp(s, off, grid), _interp(s, ai[:, 1] - pb[idx, 1], grid)
    pcp = _interp(arc, pb[:, 4], grid)
    sector_at = lambda m: int(np.interp(m, grid, pcp)) + 1
    gr = [{"m": float(g), "delta_ms": round(float(d), 1), "pb_kmh": round(float(v1), 1), "ai_kmh": round(float(v2), 1),
           "offset_m": round(float(o), 1), "dy_m": round(float(y), 1)}
          for g, d, v1, v2, o, y in zip(grid, delta, pv, av, offg, dyg)]
    zones = _zones(grid, delta, pv - av, offg, dyg, sector_at)
    total = None if as_[-1] is None or ps[-1] is None else as_[-1] - ps[-1]
    return {"which": which, "pb_ms": ps[-1], "ai_ms": as_[-1], "total_delta_ms": total, "length_m": round(float(arc[-1]), 1),
            "sectors": sectors, "grid": gr, "zones": zones}


def _zones(grid, delta, deficit, off, dy, sector_at, n=5):
    """Top n non-overlapping stretches of 100-400 m where delta grows most."""
    cand = []
    for i in range(len(grid)):
        for L in range(2, 9):
            k = i + L
            if k < len(grid):
                cand.append((delta[k] - delta[i], i, k))
    cand.sort(reverse=True)
    taken, zones = np.zeros(len(grid), bool), []
    for gain, i, k in cand:
        if gain <= 20 or len(zones) >= n:
            break
        if taken[i:k + 1].any():
            continue
        taken[i:k + 1] = True
        zones.append(_describe(grid, deficit, off, dy, i, k, gain, sector_at))
    return sorted(zones, key=lambda z: -z["lost_s"])


def _describe(grid, deficit, off, dy, i, k, gain, sector_at):
    b = max(0, int(np.searchsorted(grid, grid[i] - LOOKBACK)))
    max_off = float(off[i:k + 1].max())
    entry = float(deficit[i])
    z = {"start_m": float(grid[i]), "end_m": float(grid[k]), "lost_s": round(gain / 1000, 3),
         "sector": sector_at(grid[i]), "entry_deficit_kmh": round(entry, 1), "max_offset_m": round(max_off, 1),
         "avg_deficit_kmh": round(float(deficit[i:k + 1].mean()), 1)}
    before = slice(b, i + 1) if i > b else slice(i, i + 1)
    pre_off, pre_def = float(off[before].max()), float(deficit[before].min())
    if pre_off > LINE_M and pre_def < 0 and z["avg_deficit_kmh"] > 0 and max_off <= pre_off:
        cause = "line, then speed"
        j = b + int(np.argmax(off[before]))
        z.update(pre_from_m=float(grid[b]), pre_offset_m=round(pre_off, 1), pre_dy_m=round(float(dy[j]), 1),
                 pre_gain_kmh=round(-pre_def, 1))
    elif entry >= ENTRY_KMH:
        cause = "entry speed"
    elif max_off > LINE_M:
        cause = "line"
    else:
        cause = "driving"
    z["cause"] = cause
    z["dy_m"] = round(float(dy[i + int(np.argmax(off[i:k + 1]))]), 1)
    return z


def _fmt(m, title):
    L = [f"{title}: " + (f"{m['ai_ms'] / 1000:.2f} s vs PB {m['pb_ms'] / 1000:.2f} s ({m['total_delta_ms'] / 1000:+.2f} s)"
                         if m["total_delta_ms"] is not None else "did not finish")]
    L.append("  Sectors vs PB: " + "  ".join(f"S{x['sector']} {x['delta_ms'] / 1000:+.2f}" for x in m["sectors"]
                                            if x["delta_ms"] is not None))
    if not m["zones"]:
        L.append("  No stretch loses more than 0.02 s.")
    for z in m["zones"]:
        head = f"  S{z['sector']} {z['start_m']:.0f}-{z['end_m']:.0f} m: "
        if z["cause"] == "line, then speed":
            hi = f", {abs(z['pre_dy_m']):.0f} m {'higher' if z['pre_dy_m'] > 0 else 'lower'}" if abs(z["pre_dy_m"]) >= 1 else ""
            txt = (f"wide line from {z['pre_from_m']:.0f} m ({z['pre_offset_m']:.0f} m off the PB{hi}) keeps "
                   f"+{z['pre_gain_kmh']:.0f} km/h, then -{z['avg_deficit_kmh']:.0f} km/h")
        elif z["cause"] == "entry speed":
            txt = f"enters {z['entry_deficit_kmh']:.0f} km/h slower, avg -{z['avg_deficit_kmh']:.0f} km/h"
        elif z["cause"] == "line":
            txt = f"off the PB line (up to {z['max_offset_m']:.0f} m), avg {-z['avg_deficit_kmh']:+.0f} km/h"
        else:
            txt = f"same line, avg {-z['avg_deficit_kmh']:+.0f} km/h (inputs / drift)"
        L.append(head + txt + f" for {z['end_m'] - z['start_m']:.0f} m: {z['lost_s']:.2f} s")
    return L


def write_report(run_dir):
    """lossmap.txt (plain language) + lossmap.json for the champion and best training lap; returns the text or None."""
    rd = Path(run_dir)
    maps = {w: loss_map(rd, w) for w in ("champ", "best")}
    maps = {w: m for w, m in maps.items() if m}
    if not maps:
        return None
    lines = ["Loss map: where the AI loses time to the PB (distance along the PB line)"]
    for w, title in (("champ", "Champion"), ("best", "Best training lap")):
        if w in maps:
            lines += [""] + _fmt(maps[w], title)
    text = "\n".join(lines) + "\n"
    for name, data in (("lossmap.txt", text), ("lossmap.json", json.dumps(maps))):
        tmp = rd / f"{name}.{os.getpid()}.tmp"
        try:
            tmp.write_text(data, encoding="utf-8")
            os.replace(tmp, rd / name)
        except OSError:
            pass
    return text
