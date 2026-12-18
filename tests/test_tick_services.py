"""ensure_tick_services: starts the installed TICK version's services only on Windows, services down, TICK = the
version tickgym speaks; pushes the game folders to the optimizer. Works on Linux."""
import os, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common, config as cfgmod

tmp = Path(tempfile.mkdtemp())
cfgmod.ROOT = tmp
(tmp / "TICK").mkdir()
cur = tmp / "TICK" / "current-version"
os.environ["LOCALAPPDATA"] = str(tmp)
for v in ("3.6.1", "3.5.0"):
    for sub, exe in (("data-service", "TickDataService.exe"), ("optimizer", "TickOptimizer.exe")):
        d = tmp / "TICK" / "versions" / v / sub
        d.mkdir(parents=True)
        (d / exe).write_text("")
calls, logs, up, http = [], [], [False], []
subprocess.Popen = lambda *a, **k: (calls.append((a, k)), up.__setitem__(0, True))
common.tick_services_up = lambda: up[0]
common.time.sleep = lambda s: None
common.tickgym_needs = lambda: (3, 6)
def fake_http(method, port, path, key, body=None):
    http.append((method, port, path, key, body))
    return {"gameData": "G", "userData": "U", "packs": "P", "revision": 1} if method == "GET" else None
common._tick_http = fake_http

def run(name="nt", ver="3.6.1", services=False):
    calls.clear(); logs.clear(); http.clear(); up[0] = services
    (tmp / "runs" / "_tick_started").unlink(missing_ok=True)
    cur.write_text(ver)
    real, os.name = os.name, name
    try:
        common.ensure_tick_services(logs.append)
    finally:
        os.name = real
    return len(calls)

assert run() == 2 and "TICK 3.6.1" in logs[-1], logs
env = calls[0][1]["env"]
assert env["TickDataService__ApiKey"] == env["TickOptimizer__ApiKey"] and "3.6.1" in calls[1][0][0][0]
assert [h[:2] for h in http] == [("GET", 46321), ("PUT", 46323)] and http[1][4] == {"gameData": "G", "userData": "U", "packs": "P"}
assert run(name="posix") == 0
assert run(services=True) == 0
assert run(ver="3.5.0") == 0 and "pip install -U tickgym" in logs[0], logs
(tmp / "runs" / "_tick_started").write_text("x")             # started a moment ago by the dashboard: no second start
up[0] = False; cur.write_text("3.6.1"); calls.clear()
real, os.name = os.name, "nt"
common.ensure_tick_services(logs.append); os.name = real
assert not calls
assert "start_tick.bat" in common.tick_version_hint("PROTOCOL_VERSION") and common.tick_version_hint("x") == ""
print("tick services: OK")
