"""progress_on_line_only: no progress paid while the car is > NEAR_LINE (15 m) off the line; a rejoin pays the skipped
stretch at <= 10 m per step; off = the old payment. Usage: python tests/test_on_line_only.py (no game needed)."""
import json, os, shutil, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="tmai_online_"))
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


def run(on, plan):
    """plan: (s, off) per step, fed through a patched _progress; returns paid progress _s after each step."""
    cfg = cfgmod.coerce(dict(cfgmod.DEFAULTS, map="x", run=f"t{int(on)}", envs=1, algo="ppo", progress_on_line_only=on))
    rd = cfgmod.run_dir(cfg)
    env = T.TMEnv(cfg, rd)
    env.reset(seed=1)
    it = iter(plan)

    def fake(pos, taken):
        s, off, *dy = next(it)
        env.off_line, env.off_dy = off, (dy[0] if dy else 0.0)
        return s
    env._progress = fake
    out = []
    for _ in plan:
        env.step(env.action_space.sample() * 0 if hasattr(env.action_space, "sample") else 0)
        out.append(round(float(env._s), 3))
    env.close()
    return out


base = 0.0
plan = [(5, 1), (10, 2), (30, 50), (60, 60), (55, 70), (90, 40), (120, 5), (125, 3), (130, 2), (135, 2)]
on = run(True, plan)
check("off the line: nothing paid, no backward ratchet", on[2] == on[3] == on[4] == on[5] == on[1], on)
check("rejoin: skipped stretch paid at <= 10 m per step", all(b - a <= 10.0 + 1e-9 for a, b in zip(on, on[1:]))
      and on[6] > on[5], on)
off = run(False, plan)
check("setting off: old payment (paid while off the line)", off[3] > off[1], off)
check("on the line both agree", on[:2] == off[:2], (on[:2], off[:2]))
under = run(True, [(5, 1), (10, 2), (30, 4, 19), (60, 3, 19), (90, 2, 19), (100, 2, 0), (105, 2, 0)])
check("19 m below the line (horizontally on it): nothing paid", under[2] == under[3] == under[4] == under[1], under)
check("back up on the line: paid again", under[5] > under[4], under)
print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED")
sys.exit(1 if FAILS else 0)
