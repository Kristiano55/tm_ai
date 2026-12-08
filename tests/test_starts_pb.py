"""Practice starts are judged by YOUR PB's pace when the run has a PB: where the champion is slow vs the PB, that
stretch's start point gets the larger time loss (tloss). Without a PB, the ghost (champion) is used as before.
Straight line along z, 2 race ticks per metre (50 m/s). Usage: python tests/test_starts_pb.py"""
import json, os, shutil, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="tmai_startspb_"))
for f in REPO.glob("*.py"):
    shutil.copy(f, TMP)
os.chdir(TMP)
sys.path[:0] = [str(REPO / "tests"), str(TMP)]
(TMP / "config.json").write_text(json.dumps({"map": "x", "run": "t", "envs": 1}))

import numpy as np  # noqa: E402
import config as cfgmod  # noqa: E402
import tm_ai as T  # noqa: E402

FAILS = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f" ({extra})"))
    if not ok:
        FAILS.append(name)


def champ_tick(z):
    """Champion: 2 ticks per metre (50 m/s), but 50 ticks (0.5 s) slower across 400..700 m."""
    return 2.0 * z + 50.0 * np.clip((z - 400.0) / 300.0, 0.0, 1.0)


def run_case(name, with_pb):
    cfg = cfgmod.coerce(dict(cfgmod.DEFAULTS, map="x", run=name, envs=1, algo="ppo",
                             pb_file="pb.txt" if with_pb else ""))
    rd = cfgmod.run_dir(cfg)
    rd.mkdir(parents=True, exist_ok=True)
    z = np.arange(0.0, 1001.0, 1.0)
    pts = np.stack([np.zeros_like(z), np.zeros_like(z), z], axis=1)
    np.save(rd / "centerline.npy", pts)
    # ghost = champion: rows (metres along line, race tick)
    np.save(rd / "profile.npy", np.stack([z, champ_tick(z)], axis=1))
    # PB trace: x, y, z, race tick, checkpoints taken (PB at 2 ticks per metre, always on pace)
    tz = np.arange(0.0, 1001.0, 5.0)
    np.save(rd / "pb_trace.npy", np.stack([np.zeros_like(tz), np.zeros_like(tz), tz, 2.0 * tz,
                                           (tz >= 500).astype(float)], axis=1))
    env = T.TMEnv(cfg, rd)
    env._load_line()
    env._load_profile()
    env._load_pbprof()
    env.starts = [{"s": 100.0}, {"s": 400.0}, {"s": 700.0}]
    env.fails = np.zeros(3)
    env.tloss = np.zeros(3)
    for lap in range(5):                              # the car drives the champion's pace, lap after lap
        env._seg_k, env._seg_phi = None, 0.0
        for zz in z:
            tick = champ_tick(zz)
            phi = env._phi(zz, tick)                   # ghost (champion) pace
            env._track_loss(zz, env._loss_phi(zz, tick, phi))
    return env


def main():
    env = run_case("pb", with_pb=True)
    check("PB pace loaded for a run with a PB", env.pbprof is not None)
    t = env.tloss
    check("PB run: the stretch 400..700 m (champion slow vs PB) gets the larger loss",
          t[1] > 0.2 and t[1] > 10 * max(t[0], t[2]), repr(np.round(t, 3)))

    env = run_case("nopb", with_pb=False)
    check("no PB: no PB pace", env.pbprof is None)
    check("no PB: ghost-based loss unchanged (champion = ghost, no loss)",
          float(np.max(env.tloss)) < 1e-9, repr(np.round(env.tloss, 4)))

    print("ALL PASSED" if not FAILS else f"FAILED: {FAILS}")
    shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
