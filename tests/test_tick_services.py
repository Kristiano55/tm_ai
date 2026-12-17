"""ensure_tick_services: starts start_tick35.bat only on Windows, services down, TICK not 3.5. Works on Linux."""
import os, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common, config as cfgmod

tmp = Path(tempfile.mkdtemp())
cfgmod.ROOT = tmp
(tmp / "start_tick35.bat").write_text("rem")
(tmp / "TICK").mkdir()
cur = tmp / "TICK" / "current-version"
os.environ["LOCALAPPDATA"] = str(tmp)
calls, logs, up = [], [], [False]
subprocess.Popen = lambda *a, **k: (calls.append(a), up.__setitem__(0, True))
common.tick_services_up = lambda: up[0]
common.time.sleep = lambda s: None

def run(name="nt", ver="3.6.1", services=False):
    calls.clear(); logs.clear(); up[0] = services
    (tmp / "runs" / "_tick35_started").unlink(missing_ok=True)
    cur.write_text(ver)
    real, os.name = os.name, name
    try:
        common.ensure_tick_services(logs.append)
    finally:
        os.name = real
    return len(calls)

assert run() == 1 and "TICK 3.6.1" in logs[0], logs
assert run(name="posix") == 0
assert run(ver="3.5.0") == 0
assert run(services=True) == 0
subprocess.Popen = lambda *a, **k: calls.append(a)          # services never come up
assert run() == 1 and "did not come up" in logs[0], logs
calls.clear(); logs.clear()                                 # second caller within 30 s: waits, no 2nd start
common.ensure_tick_services(logs.append) if os.name == "nt" else None
os.name, real = "nt", os.name
try:
    common.ensure_tick_services(logs.append)
finally:
    os.name = real
assert calls == [], calls
assert "start_tick35.bat" in common.tick_version_hint("PROTOCOL_VERSION")
print("test_tick_services OK")
