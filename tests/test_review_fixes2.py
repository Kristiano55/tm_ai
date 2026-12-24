"""Fixes of the 2026-12-24 review: the line survives a restart, practice starts (own line, off the line, blame), dashboard
Stop timer / restart after a crash / next test, target check only for a driver that finishes, copies of the network.
Usage: python tests/test_review_fixes2.py   (a few seconds, fake tickgym)"""
import json, os, shutil, sys, tempfile, time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="tmai_review2_"))
for f in REPO.glob("*.py"):
    shutil.copy(f, TMP)
os.chdir(TMP)
sys.path[:0] = [str(REPO / "tests"), str(TMP)]

import numpy as np  # noqa: E402

import config as C  # noqa: E402
import dashboard as D  # noqa: E402
import iqn  # noqa: E402
import tm_ai as T  # noqa: E402

FAILS = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f" ({extra})"), flush=True)
    if not ok:
        FAILS.append(name)


MAP, PB = "fake:1000:asphalt", TMP / "pb.txt"
PB.write_text("0 accel 1\n")
cfg = C.coerce({"algo": "iqn", "run_type": "base", "base_name": "u", "map": MAP, "pb_file": str(PB), "curriculum_p": 0.9,
                "iqn_mid_start_p": 0.0, "own_line_s": 2.0, "map_pool": [{"map": MAP, "pb_file": str(PB)}]})
rd = TMP / "runs" / "_base" / "u" / "maps" / "m"
rd.mkdir(parents=True)
x_of = lambda: float(np.load(rd / "centerline.npy")[100][0])


def champion(off):
    """A champion driving `off` m beside the record's line, 0.3 s slower."""
    tr = np.load(rd / "pb_trace.npy").copy()
    tr[:, 0] += off
    tr[:, 3] *= 1.02
    T.save_npy(rd / "champ_trace.npy", tr)
    T.write_json(rd / "best.json", {"champion_ms": int(tr[-1, 3] * 10)})
    T.write_json(rd / "champion_actions.json", {"ms": int(tr[-1, 3] * 10), "acts": [[0, 0]] * 275, "ticks": 5})


def line_after_restart():
    T.prepare_guide(cfg, rd)
    champion(9.0)
    T.own_line_update(cfg, rd)
    first = x_of()
    T.prepare_guide(cfg, rd)                              # what every Start does
    T.own_line_update(cfg, rd)
    check("a restart keeps the run's own line", (first, x_of()) == (9.0, 9.0), (first, x_of()))
    T.build_guide(rd)                                     # a run damaged by the old Start: on its own line, record's line
    T.prepare_guide(cfg, rd)
    check("... and gives it back to a run that lost it", x_of() == 9.0 and T.own_on(rd), x_of())
    PB.write_text("0 accel 1\n\n")
    os.utime(PB, (1, 1))                                  # another record file: everything starts from its line
    T.prepare_guide(cfg, rd)
    check("a new record file: its own line", x_of() == 0.0 and not T.own_on(rd), x_of())


def practice_starts():
    q = T.Curriculum(rd, cfg)
    q.WAIT_S = 0
    for _ in range(60):
        q.add({"finished": True, "race_ms": 15000, "cp": 2, "cp0": 0})
    q.update(now=1), q.update(now=2)                      # pace practice from the finish back
    champion(9.0)
    T.own_line_update(cfg, rd)
    e = T.TMEnv(cfg, rd)
    n = sum(e.reset() is not None and e.start_i is not None for _ in range(30))
    check("pace practice also on the run's own line", e.own and n > 15 and any(s.get("pb") for s in e.starts), (e.own, n))
    champion(30.0)                                        # a champion on another road: its line is 30 m away from these states
    T.build_own_line(rd)
    os.utime(rd / "centerline.npy", (5, 5))
    e.reset()
    e.starts[0]["pos"] = np.asarray([30.0, *e.starts[0]["pos"][1:]])
    e._starts_line = None
    picks = {e._pick_start() for _ in range(40)}
    check("no practice start that is off the line", picks == {0} and e._cur_pick() in (0, None), (picks, e._cur_pick()))
    e.starts = [{"s": 100.0}, {"s": 500.0}, {"s": 80.0}, {"s": 480.0}]     # champion's points, then the record's
    e.fails, e.start_i = np.zeros(4), None
    e._blame(490.0, True)
    check("a crash counts for the start point right before it", e.fails.tolist() == [0, 0, 0, 1], e.fails)
    e.close()


def target_check():
    T.target_check_start(rd, {}, 1, [1, 0, 0, 1, 1])
    a = (rd / "target_check.json").exists()
    T.target_check_start(rd, {}, 1, [1, 1, 0, 1, 1])
    check("a new line is only checked with a driver that finishes", not a and (rd / "target_check.json").exists())


def dash():
    class Once(BaseException):
        pass
    timers, kills, starts = [], [], []
    D.threading.Timer = lambda *a, **k: timers.append(a) or type("X", (), {"start": lambda s: None})()
    C.CONFIG_PATH.write_text(json.dumps(cfg))
    b = C.run_dir(cfg)
    T.write_json(b / "status.json", {"state": "running", "heartbeat": time.time()})
    D.PROC.update(p=None, kind="train")
    D.stop()
    check("Stop: no kill timer for a training this dashboard didn't start", (b / "STOP").exists() and not timers, timers)
    (b / "STOP").unlink()
    naps = []

    def nap(s):
        naps.append(s)
        if naps.count(15) > 2:                            # two rounds of the guard
            raise Once
    D.time = type("Tm", (), {"sleep": staticmethod(nap), "time": time.time, "strftime": time.strftime})
    D.start, D.kill_pid = (lambda *a, **k: starts.append(a)), kills.append
    for reason, want in (("crashed: car 1 failed", 1), ("stopped by user", 1), ("out of memory: x", 1)):
        T.write_json(b / "status.json", {"state": "stopped", "reason": reason, "heartbeat": time.time()})
        naps.clear()
        try:
            D.frozen_guard()
        except Once:
            pass
        check(f"after '{reason}': started again {'once' if reason[0] == 'c' else 'not'}", len(starts) == want and not kills, starts)
    D.time = time
    s = D.Store()
    ev = [{"k": "start", "t": 1}] + [{"k": "lap", "ms": None, "mid": 0, "t": 2}] * 30 + [{"k": "test", "lap_n": 27, "t": 3}]
    ev = ev * 2 + [{"k": "lap", "ms": 5, "mid": 0, "t": 4}] * 2 + [{"k": "lap", "ms": 5, "mid": 0, "search": 1, "t": 4}]
    for x in ev:
        s._add(dict(x))
    check("next champion test: laps since the last one, over restarts", s.since_test == 2
          and [t["lap_n"] for t in s.tests] == [27, 57] and s.best == 5 and len(s.laps) == 3, (s.since_test, s.tests))


def states():
    f = TMP / "st" / "latest.pt"
    f.parent.mkdir()
    f.write_text("x")
    for st in range(0, 6_000_000, 400_000):
        iqn.keep_state(f, st, n=3)
    check("a copy of the network per million steps, the newest kept", [x.name for x in sorted((f.parent / "states").iterdir())]
          == ["latest_0003M.pt", "latest_0004M.pt", "latest_0005M.pt"], sorted((f.parent / "states").iterdir()))


if __name__ == "__main__":
    line_after_restart()
    practice_starts()
    target_check()
    dash()
    states()
    print("ALL PASSED" if not FAILS else f"FAILED: {FAILS}")
    os.chdir(REPO)
    shutil.rmtree(TMP, ignore_errors=True)
    os._exit(1 if FAILS else 0)
