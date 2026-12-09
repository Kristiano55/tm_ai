"""Recall block (optional PPO input, new runs only): what the car did 0.5 / 1.0 / 1.5 / 2.0 s ago. No game needed.
Usage: python tests/test_recall.py -> PASS/FAIL per check, exit 1 on failure. Off = byte-identical observation."""
import json, os, shutil, sys, tempfile
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="tmai_recall_"))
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


def make_cfg(name, **extra):
    cfg = cfgmod.coerce(dict(cfgmod.DEFAULTS, map="x", run=name, envs=1, algo="ppo"))
    cfg.update(extra)                     # _keys are run-time flags (coerce would drop them)
    return cfg


def rundir(cfg):
    rd = cfgmod.run_dir(cfg)
    rd.mkdir(parents=True, exist_ok=True)
    return rd


def drive(env, steps, steer=0.0, mode=0.0):
    obs = None
    for _ in range(steps):
        obs, *_ = env.step(np.array([steer, mode], dtype=np.float32))
    return obs


def block(env, obs):
    """The 16 recall floats: right after the surface block, i.e. at TMEnv.N_BASE (before the depth picture)."""
    return np.asarray(obs[T.TMEnv.N_BASE:T.TMEnv.N_BASE + T.N_RECALL]) if env.recall_on else None


def main():
    # (1) recall off: same observation as an env built without the key, seeded reset + steps
    cfg_a = make_cfg("off_a")
    cfg_b = make_cfg("off_b", _recall=False)
    ea, eb = T.TMEnv(cfg_a, rundir(cfg_a)), T.TMEnv(cfg_b, rundir(cfg_b))
    oa, _ = ea.reset(seed=1)
    ob, _ = eb.reset(seed=1)
    same = np.array_equal(oa, ob)
    for _ in range(5):
        oa = drive(ea, 1, 0.3, 0.0)
        ob = drive(eb, 1, 0.3, 0.0)
        same = same and np.array_equal(oa, ob)
    check("recall off: obs length unchanged", len(oa) == T.TMEnv.N_BASE + len(ea.lidar.rays) + T.N_PRIV, len(oa))
    check("recall off: obs byte-identical to an env without the key", same and not ea.recall_on)
    ea.close() if hasattr(ea, "close") else None

    # (2) recall on: 16 longer, block sits right before the lidar, changes while driving, spawn after reset
    cfg_on = make_cfg("on", _recall=True)
    eo = T.TMEnv(cfg_on, rundir(cfg_on))
    check("recall on: N_BASE grows by 16", eo.N_BASE == ea.N_BASE + T.N_RECALL, (eo.N_BASE, ea.N_BASE))
    o0, _ = eo.reset(seed=1)
    check("recall on: obs 16 longer", len(o0) == len(oa) + T.N_RECALL, (len(o0), len(oa)))
    blk0 = block(eo, o0)
    check("recall on: spawn history = one repeated sample (speed 0)",
          np.allclose(blk0.reshape(4, 4), blk0[:4]) and blk0[3] == 0.0, blk0)
    rest = np.concatenate([o0[:ea.N_BASE], o0[ea.N_BASE + T.N_RECALL:]])
    ref, _ = ea.reset(seed=1)
    check("recall on: everything except the block equals the off obs", np.array_equal(rest, ref))
    o = drive(eo, 50, 0.0, 0.0)                    # gas for 2.5 s: 2.0 s ago (oldest) is the 10th step
    blk = block(eo, o)
    check("recall on: block changes while driving (speeds grow, oldest first)",
          blk[3] < blk[7] < blk[11] < blk[15] and blk[3] > 0.0, np.round(blk, 3))
    eo.reset(seed=1)
    o1 = eo._obs(eo._last_t, eo._s)
    check("recall on: after a new reset the block is the spawn sample again",
          np.allclose(block(eo, o1).reshape(4, 4), block(eo, o1)[:4]) and block(eo, o1)[3] == 0.0)

    # (3) mid-track start restores the recall history saved with the start point
    cfg_s = make_cfg("starts", _recall=True, algo="ppo")
    rd = rundir(cfg_s)
    n_acts = 800
    (rd / "champion_actions.json").write_text(json.dumps({"acts": [[0, 0]] * n_acts, "ticks": 5}))
    (rd / "best.json").write_text(json.dumps({"champion_ms": 13000}))
    es = T.TMEnv(cfg_s, rd)
    es.mid_p, es.jit_s = 1.0, 0.0
    es.reset(seed=1)                             # builds the start points (replays the champion's inputs)
    check("mid-start: start points built with recall history", len(es.starts) > 0 and
          all(len(st.get("recall", [])) == es._rdq.maxlen for st in es.starts), len(es.starts))
    st = es.starts[es.start_i] if es.start_i is not None else None
    check("mid-start: a start point was restored", st is not None)
    if st is not None:
        b = block(es, es._last_obs)
        exp = np.concatenate([np.asarray(st["recall"][-1 - k * es._rlag], dtype=np.float32) for k in (4, 3, 2, 1)])
        check("mid-start: restored block = the start point's saved history (not the spawn sample)",
              np.allclose(b, exp, atol=1e-6) and b[3] > 0.0, np.round(b, 3))

    # (4) fit_layout picks the right flags for all 4 combos
    base = T.TMEnv.N_BASE
    ok = True
    for rec in (0, 1):
        for dep in (0, 1):
            n = base + rec * T.N_RECALL + dep * T.N_DEPTH + 41 + T.N_PRIV
            model = SimpleNamespace(observation_space=SimpleNamespace(shape=(n,)))
            c = T.fit_layout({"depth_view": None, "_recall": None}, model)
            good = bool(c["_recall"]) == bool(rec) and bool(c["depth_view"]) == bool(dep)
            ok = ok and good
            check(f"fit_layout recall={rec} depth={dep}", good, c)
    check("fit_depth is an alias of fit_layout", T.fit_depth is T.fit_layout)

    print("ALL PASSED" if not FAILS else f"FAILED: {FAILS}")
    shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
