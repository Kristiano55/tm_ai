"""Retry after a crash (iqn_retry): the next practice start is the car's own state 1.5-4.5 s before the crash.
Usage: python tests/test_retry.py   (a few seconds, fake tickgym with a wall at z = 700)"""
import os, shutil, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="tmai_retry_"))
for f in REPO.glob("*.py"):
    shutil.copy(f, TMP)
os.chdir(TMP)
os.environ["TICKGYM_FAKE_WALL"] = "700"
sys.path[:0] = [str(REPO / "tests"), str(TMP)]

import numpy as np  # noqa: E402

import config as C  # noqa: E402
import tm_ai as T  # noqa: E402

FAILS = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f" ({extra})"), flush=True)
    if not ok:
        FAILS.append(name)


Path("pb.txt").write_text("0 accel 1\n9300 accel 0\n9300 brake 1\n10800 brake 0\n10800 accel 1\n")       # brakes for the wall


def env_of(run, **kw):
    cfg = C.coerce(dict({"algo": "iqn", "map": "x", "run": run, "pb_file": "pb.txt", "iqn_mid_start_p": 1.0, "curriculum_p": 0.0}, **kw))
    rd = C.run_dir(cfg)
    rd.mkdir(parents=True, exist_ok=True)
    T.prepare_guide(cfg, rd)
    return T.TMEnv(cfg, rd)


def lap(e, mode=0):
    while True:
        _, _, term, trunc, info = e.step(np.array([len(e.STEER) // 2, mode]))
        if term or trunc:
            return info


e = env_of("a", iqn_retry=1.0)
e.spawn_next = True
e.reset()
crash = lap(e)
check("the lap crashed at the wall", not crash["finished"] and 650 < crash["z"] < 750 and "retry" not in crash, crash)
kept = len(e.g.snapshots())
check("one start point kept, the lap's other snapshots freed", e.back is not None and e.roll == [] and kept == len(e.starts) + 1,
      (kept, len(e.starts)))
gap = e.top[1] - e.back["tick"]
check("it is 1.5-4.5 s before the crash", 150 <= gap <= 450, gap)
back = e.back
e.jit_s, e.spawn_next = 0.0, False
e.reset()
check("the next practice start is that state", e.retried and e.start_i is not None and abs(e.start_s - back["s"]) < 1
      and abs(e.prev_speed - back["speed"]) < 1e-6, (e.start_s, back["s"]))
info = lap(e)
check("marked in the log, crashes again and leaves its own start point", info.get("retry") == 1 and info["mid"] and e.back is not back, info)
e.spawn_next = True
e.reset()
info = {}
while "end" not in info or not info["end"]:               # slowly past the wall: a finished lap leaves nothing
    _, _, _, _, info = e.step(np.array([len(e.STEER) // 2, 0 if e.prev_speed < 19 or info.get("z", 0) > 701 else 1]))
check("no crash: nothing to retry, no snapshot left over", info["finished"] and e.back is None and len(e.g.snapshots()) == len(e.starts), info)
e.close()
e = env_of("b", iqn_retry=0.0)
e.spawn_next = True
e.reset()
lap(e)
check("off: no snapshots during laps", e.back is None and e.roll == [] and len(e.g.snapshots()) == len(e.starts))
e.close()
print("ALL PASSED" if not FAILS else f"FAILED: {FAILS}")
os.chdir(REPO)
shutil.rmtree(TMP, ignore_errors=True)
sys.exit(1 if FAILS else 0)
