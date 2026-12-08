"""GPU load check via nvidia-smi (stdlib only, never raises).

other_gpu_load() -> (utilization_percent, [process names]) or None (no nvidia-smi / query failed).
Cached for 60 s. Used before the IQN learner starts (so the utilisation is other programs) and in the
profiling line (is a game process on the GPU?)."""
import re
import shutil
import subprocess
import time

CACHE_S = 60.0
_cache = {"t": 0.0, "v": None, "ok": False}
_PLAIN_ROW = re.compile(r"\|\s+\d+\s+\S+\s+\S+\s+(\d+)\s+(C\+G|C|G)\s+(.+?)\s+(?:N/A|\d+\s*MiB)\s*\|")
NO_WINDOW = 0x08000000   # CREATE_NO_WINDOW (no console flash on Windows)


def _smi(args):
    """stdout of nvidia-smi with args, or None (missing, timeout, error, non-zero exit)."""
    try:
        exe = shutil.which("nvidia-smi") or "nvidia-smi"
        r = subprocess.run([exe] + list(args), capture_output=True, text=True, timeout=5,
                           creationflags=NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0)
        if r.returncode != 0:
            return None
        return r.stdout
    except Exception:
        return None


def parse_util(text):
    """'42\n' (one line per GPU, --format=csv,noheader,nounits) -> highest utilisation, or None."""
    vals = []
    for line in (text or "").splitlines():
        s = line.strip()
        if s.isdigit():
            vals.append(int(s))
    return max(vals) if vals else None


def _base(name):
    name = (name or "").strip().strip('"')
    if not name or name.upper() in ("N/A", "[N/A]"):
        return ""
    return re.split(r"[\\/]", name)[-1].strip()


def parse_procs(compute_text, plain_text):
    """Process names from `--query-compute-apps=process_name` (csv, noheader) and from the plain nvidia-smi
    process table (C+G / G rows; names may be truncated with '...'). Returns unique names, in order."""
    names = []
    for line in (compute_text or "").splitlines():
        n = _base(line.split(",")[0]) if line.strip() else ""
        if n and n not in names:
            names.append(n)
    for m in _PLAIN_ROW.finditer(plain_text or ""):
        n = _base(m.group(3))
        if n and n not in names:
            names.append(n)
    return names


def other_gpu_load():
    """(util_percent, [process names]) or None. Never raises. Cached 60 s."""
    now = time.time()
    if now - _cache["t"] < CACHE_S and _cache["t"] > 0:
        return _cache["v"]
    v = None
    try:
        util = parse_util(_smi(["--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]))
        if util is not None:
            procs = parse_procs(_smi(["--query-compute-apps=process_name", "--format=csv,noheader,nounits"]),
                                _smi([]))
            v = (util, procs)
    except Exception:
        v = None
    _cache.update(t=now, v=v)
    return v


def game_on_gpu(procs):
    """The Trackmania / ManiaPlanet process names among procs (for the warnings)."""
    return [p for p in (procs or []) if "trackmania" in p.lower() or "maniaplanet" in p.lower()]


def gpu_note(util, procs, effect=None):
    """Warning text when another program uses the GPU (None when the load is below 20 %). effect = what it costs."""
    if util is None or util < 20:
        return None
    games = game_on_gpu(procs)
    who = ", ".join(games) if games else "another program"
    effect = effect or "the learner gets about that much slower"
    return (f"Warning: another program is using {util} % of the GPU ({who}): {effect}. "
            "Close the game while training (TICK does not need it).")
