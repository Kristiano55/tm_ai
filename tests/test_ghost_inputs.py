"""IQN v1 ghost inputs (no game). Usage: python tests/test_ghost_inputs.py -> PASS/FAIL per check, exit 1 on failure.
New IQN v1 runs do not see the ghost (iqn_ghost_inputs False -> iqn.json ghost_in False): the ghost entries of the
observation are 0, everything else (rewards, lap cuts, obs layout) is identical. Existing runs keep theirs."""
import json, os, shutil, sys, tempfile, traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="tmai_ghost_"))
for f in REPO.glob("*.py"):
    shutil.copy(f, TMP)
os.chdir(TMP)
sys.path[:0] = [str(REPO / "tests"), str(TMP)]
(TMP / "config.json").write_text(json.dumps({"map": "x", "run": "t", "envs": 1}))

import numpy as np  # noqa: E402
import config as cfgmod  # noqa: E402
import iqn  # noqa: E402
import tm_ai as T  # noqa: E402

RESULTS = []


def check(fn):
    try:
        fn()
        RESULTS.append(True)
        print(f"PASS {fn.__name__}")
    except Exception:
        RESULTS.append(False)
        print(f"FAIL {fn.__name__}")
        traceback.print_exc()


def mkcfg(run, **kw):
    return cfgmod.coerce(dict(cfgmod.DEFAULTS, map="x", run=run, envs=1, algo="iqn", **kw))


def make_profile(run):
    """A ghost for the run: a 30 m/s pace along the fake line (profile.npy = arc length, race tick)."""
    cfg = mkcfg(run)
    rd = cfgmod.run_dir(cfg)
    env = T.TMEnv(iqn.layout_cfg(cfg, rd, quiet=True), rd)
    env.reset(seed=7)
    rd.mkdir(parents=True, exist_ok=True)
    # the reference line = the fallback route (start -> checkpoints), densified; the ghost = a 30 m/s pace on it
    cum, route = np.asarray(env.cum), np.asarray(env.route, dtype=np.float64)
    s = np.linspace(0.0, cum[-1], 401)
    pts = np.column_stack([np.interp(s, cum, route[:, i]) for i in range(3)])
    env.close()
    np.save(rd / "centerline.npy", pts)
    T.save_npy(rd / "profile.npy", np.column_stack([s, s / 30.0 * 100.0]))
    T.write_json(rd / "profile.json", {"ms": int(s[-1] / 30.0 * 1000)})
    return rd


def rollout(run, ghost_in, steps=300, laps=2):
    """Same fixed actions, same seed: returns the observations and rewards."""
    cfg = iqn.layout_cfg(mkcfg(run, _ghost_in=ghost_in), cfgmod.run_dir(mkcfg(run)), quiet=True)
    cfg["_ghost_in"] = ghost_in
    env = T.TMEnv(cfg, cfgmod.run_dir(cfg))
    obs_all, rew = [], []
    for lap in range(laps):
        obs, _ = env.reset(seed=7 + lap)
        obs_all.append(obs.copy())
        for k in range(steps):
            obs, r, te, tr, info = env.step(np.array([10, k % 3]))
            obs_all.append(obs.copy())
            rew.append(float(r))
            if te or tr:
                break
    env.close()
    return np.array(obs_all), np.array(rew)


def test_ghost_entries_zero():
    make_profile("gh_obs")
    on, r_on = rollout("gh_obs", True)
    off, r_off = rollout("gh_obs", False)
    assert on.shape == off.shape, (on.shape, off.shape)
    diff = np.where(np.any(on != off, axis=0))[0]
    assert len(diff) == 5 and np.all(np.diff(diff) == 1), f"ghost block should be 5 contiguous entries: {diff}"
    assert np.all(off[:, diff] == 0.0), "ghost entries are not 0 with ghost inputs off"
    assert np.any(on[:, diff] != 0.0), "ghost entries are all 0 with ghost inputs on (no ghost loaded?)"
    same = np.ones(on.shape[1], bool)
    same[diff] = False
    assert np.array_equal(on[:, same], off[:, same]), "other observation entries changed"
    assert np.array_equal(r_on, r_off), "rewards changed"


def test_default_is_off_for_new_runs():
    cfg = iqn.layout_cfg(mkcfg("gh_new"), cfgmod.run_dir(mkcfg("gh_new")), quiet=True)
    assert cfg["_ghost_in"] is False, cfg["_ghost_in"]
    on = mkcfg("gh_new2")
    on["iqn_ghost_inputs"] = True                         # (coerce() drops keys that are not in DEFAULTS)
    cfg = iqn.layout_cfg(on, cfgmod.run_dir(on), quiet=True)
    assert cfg["_ghost_in"] is True
    for algo in ("ppo", "iqn2"):
        c = dict(mkcfg("gh_new3"), algo=algo)
        c = iqn.layout_cfg(c, cfgmod.run_dir(c), quiet=True) if algo == "iqn2" else c
        assert c.get("_ghost_in", True) is True, algo


def test_existing_run_keeps_ghost():
    rd = cfgmod.run_dir(mkcfg("gh_old"))
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "latest.pt").write_bytes(b"x")                  # a model exists: resume keeps the run's layout
    T.write_json(rd / "iqn.json", {"n_act": 63, "levels": 21, "modes": 3})          # no ghost_in key
    assert iqn.layout_cfg(mkcfg("gh_old"), rd, quiet=True)["_ghost_in"] is True
    T.write_json(rd / "iqn.json", {"n_act": 63, "levels": 21, "modes": 3, "ghost_in": False})
    assert iqn.layout_cfg(mkcfg("gh_old"), rd, quiet=True)["_ghost_in"] is False


if __name__ == "__main__":
    for f in (test_ghost_entries_zero, test_default_is_off_for_new_runs, test_existing_run_keeps_ghost):
        check(f)
    print("ALL PASS" if all(RESULTS) else "SOME FAILED")
    sys.exit(0 if all(RESULTS) else 1)
