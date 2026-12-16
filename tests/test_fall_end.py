"""fall_end_s: a lap ends "stuck" (why "fell") after fall_end_s on the ground more than NEAR_LINE (15 m) below the
line while progress is held; airborne steps (bounces) keep the count; 0 = off. Usage: python tests/test_fall_end.py
(no game needed)."""
import json, os, shutil, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="tmai_fall_"))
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


def make_env(fall=1.0):
    cfg = cfgmod.coerce(dict(cfgmod.DEFAULTS, map="x", run="t", envs=1, algo="ppo", fall_end_s=fall))
    env = T.TMEnv(cfg, cfgmod.run_dir(cfg))
    env.reset(seed=1)
    return env


def run(plan, fall=1.0):
    """plan: (off, dy_signed, contact) per step through a patched _progress (s keeps rising, so nothing else ends the
    lap); returns (step number the lap ended on or None, why)."""
    env = make_env(fall)
    it, cur = iter(plan), {}
    step0 = env.g.step

    def step(*a, **k):
        t = step0(*a, **k)
        t.wheels.contact = [cur["c"]] * 4
        return t
    env.g.step = step

    def fake(pos, taken):
        env.off_line, env.off_dy_s = cur["off"], cur["dy"]
        env.off_dy = abs(cur["dy"])
        return float(pos[2])
    env._progress = fake
    try:
        for n, (off, dy, c) in enumerate(plan, 1):
            cur.update(off=off, dy=dy, c=c)
            _, _, term, trunc, info = env.step(np.zeros(2))
            if term or trunc:
                return n, env.why
        return None, ""
    finally:
        env.close()


N = 40
n, why = run([(2, -20, 1)] * N)
check("20 m below + on the ground: ends on step 20 (1 s at 50 ms), why 'fell'", (n, why) == (20, "fell"), (n, why))
check("20 m below, never touching the ground: never ends", run([(2, -20, 0)] * N)[0] is None)
check("14 m below: never ends", run([(2, -14, 1)] * N)[0] is None)
check("20 m above: never ends", run([(2, 20, 1)] * N)[0] is None)
check("fall_end_s 0: never ends", run([(2, -20, 1)] * N, fall=0.0)[0] is None)
n, why = run([(2, -20, 1)] * 10 + [(2, -20, 0)] * 4 + [(2, -20, 1)] * 20)
check("bounce: 0.5 s below, 0.2 s airborne, 0.5 s again -> ends on step 24", (n, why) == (24, "fell"), (n, why))
n, _ = run([(2, -20, 1)] * 10 + [(2, -5, 1)] + [(2, -20, 1)] * 20)
check("back near the line resets the count", n == 31, n)

# progress still paid: progress_on_line_only off -> held is never True -> never a fall
cfg = cfgmod.coerce(dict(cfgmod.DEFAULTS, map="x", run="t2", envs=1, algo="ppo", progress_on_line_only=False))
env = T.TMEnv(cfg, cfgmod.run_dir(cfg))
env.reset(seed=1)


def fake2(pos, taken):
    env.off_line, env.off_dy_s, env.off_dy = 2.0, -20.0, 20.0
    return float(pos[2])
env._progress = fake2
ends = [env.step(np.zeros(2))[2] for _ in range(N)]
env.close()
check("progress_on_line_only off (progress paid): never ends", not any(ends))

# the real _progress: a car on a road 19 m beneath the line's plateau reads ~-19 m (matched point does not slide
# onto the lower start of the line behind it or the descent ahead)
env = make_env()
z = np.arange(0.0, 401.0)
y = np.interp(z, [0, 100, 150, 250, 290, 400], [0, 0, 19, 19, 0, 0])
env.dense = T.dense_line(np.stack([np.zeros_like(z), y, z], axis=1))
env.cp_arc, env.di = None, 0
for zz in range(0, 160, 2):                          # on the line up the ramp
    env._progress(np.array([0.0, float(np.interp(zz, z, y)), float(zz)]), 0)
dys = []
for zz in range(160, 235, 2):                        # fell off at z 160, on the lower road 8 m to the side
    env._progress(np.array([8.0, 0.0, float(zz)]), 0)
    dys.append(env.off_dy_s)
env.close()
check("real _progress: 19 m below the plateau reads dy -19", max(dys) < -18.9 and min(dys) > -19.1, dys)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED")
sys.exit(1 if FAILS else 0)
