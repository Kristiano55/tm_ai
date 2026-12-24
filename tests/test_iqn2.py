"""IQN v2 unit tests on the fake tickgym (no game). Usage: python tests/test_iqn2.py [name ...]
Runs in a temp copy of the repo (runs/ and config.json are written there)."""
import json, os, shutil, sys, tempfile, traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="tmai_iqn2_"))
for f in REPO.glob("*.py"):
    shutil.copy(f, TMP)
os.chdir(TMP)
sys.path[:0] = [str(REPO / "tests"), str(TMP)]
(TMP / "config.json").write_text(json.dumps({"map": "x", "run": "t", "envs": 1}))

import numpy as np  # noqa: E402
import config as cfgmod  # noqa: E402
import tm_ai as T  # noqa: E402

TESTS = []


def test(f):
    TESTS.append(f)
    return f


def mkcfg(**kw):
    c = cfgmod.coerce(dict(cfgmod.DEFAULTS, map="x", run=kw.pop("run", "t"), envs=1, **kw))
    return c


def env_for(algo, run="t", **kw):
    import iqn
    cfg = mkcfg(algo=algo, run=run, **kw)
    rd = cfgmod.run_dir(cfg)
    if algo in ("iqn", "iqn2"):
        cfg = iqn.layout_cfg(cfg, rd, quiet=True)
    return T.TMEnv(cfg, rd), cfg


# --- Task 1 ---------------------------------------------------------------------------------------------------
@test
def config_accepts_iqn2():
    c = mkcfg(algo="iqn2")
    assert c["algo"] == "iqn2", c["algo"]
    for k, d in (("cam_w", 32), ("cam_h", 8), ("cam_fov", 120.0), ("iqn2_actions", "keys12"), ("frontier_p", 0.5)):
        assert c[k] == d, (k, c[k])


@test
def keys12_actions():
    env, cfg = env_for("iqn2", run="k12")
    assert env.iqn and env.iqn2
    assert list(env.STEER) == [-127, 0, 127], env.STEER
    assert env.nvec == [3, 4], env.nvec
    env.close()


@test
def iqn_layout_unchanged():
    env, cfg = env_for("iqn", run="old")
    assert len(env.STEER) == 21 and env.nvec[1] == 3 and not env.iqn2
    env.close()


# --- Task 2 ---------------------------------------------------------------------------------------------------
@test
def camera_adds_two_channels():
    e1, _ = env_for("iqn", run="c1", surf_more=False, grip_inputs=False)   # what v2 never has
    e2, cfg = env_for("iqn2", run="c2")
    n = cfg["cam_w"] * cfg["cam_h"]
    o1, _ = e1.reset()
    o2, _ = e2.reset()
    assert len(o2) == len(o1) + 2 * n, (len(o1), len(o2), n)
    assert e2.observation_space.shape == (len(o2),)
    assert len(e2.lidar.rays) == len(e1.lidar.rays) + n
    assert e2.cam_n == n and e2.n_float == len(o1)
    cam = o2[len(o1) - len(e1.lidar.rays) + len(e1.lidar.rays):]       # after the 41 normal lidar values
    assert cam.min() >= 0.0 and cam.max() <= 1.0
    o2b, *_ = e2.step(np.array([1, 0]))
    assert len(o2b) == len(o2)
    e1.close(); e2.close()


@test
def camera_grid_directions():
    import env as E
    yaws, pitches = E.cam_dirs(4, 2, 120.0)
    assert len(yaws) == 8 and min(yaws) == -60 and max(yaws) == 60
    assert max(pitches) == 15 and min(pitches) == -35


# --- Task 3 ---------------------------------------------------------------------------------------------------
@test
def iqn2_net_forward_and_grads():
    import torch, iqn
    w, h, nf, A = 8, 4, 50, 12
    n_in = nf + 2 * w * h + 1
    net = iqn.make_net({"arch": "iqn2", "cam": [w, h], "n_float": nf}, n_in, A)
    assert isinstance(net, iqn.IQN2Net)
    x = torch.rand(5, n_in)
    q = net(x, torch.rand(5, 8))
    assert q.shape == (5, 8, A), q.shape
    q.mean().backward()
    g = net.conv[0].weight.grad
    assert g is not None and float(g.abs().sum()) > 0
    assert net.norm_part(x).shape == (5, nf + 1)
    assert torch.equal(net.norm_part(x)[:, -1], x[:, -1])          # the time-left input is a float input
    old = iqn.make_net(None, 30, 63)
    assert type(old) is iqn.IQNNet and old.norm_part(torch.rand(2, 30)).shape == (2, 30)


@test
def train_iqn2_smoke():
    import subprocess
    d = Path(tempfile.mkdtemp(prefix="tmai_smoke_"))
    for f in REPO.glob("*.py"):
        shutil.copy(f, d)
    (d / "config.json").write_text(json.dumps({"map": "x", "run": "s", "envs": 2, "test_every_laps": 3,
                                               "time_limit_min": 2, "algo": "iqn2", "iqn_buffer": 20000,
                                               "discord_webhook": "https://example.invalid/hook-SECRET1",
                                               "github_token": "ghp_SECRET2"}))
    env = dict(os.environ, PYTHONPATH=str(REPO / "tests"), TMAI_IQN_WARMUP="2000", TMAI_PROF_S="20")
    p = subprocess.run([sys.executable, "-u", "tm_ai.py", "train"], cwd=d, env=env, capture_output=True, text=True,
                       timeout=300)
    log = p.stdout + p.stderr
    ev = [json.loads(l) for l in open(d / "runs" / "s" / "events.jsonl")]
    meta = json.loads((d / "runs" / "s" / "iqn.json").read_text())
    line = json.loads((d / "runs" / "s" / "centerline.json").read_text())
    shutil.rmtree(d, ignore_errors=True)
    assert p.returncode == 0, log[-2000:]
    assert meta.get("net", {}).get("arch") == "iqn2", meta
    ups = [e for e in ev if e["k"] == "upd"]
    assert ups and ups[-1]["u"] > 0, log[-2000:]
    assert any(e["k"] == "lap" for e in ev)
    prof = [e for e in ev if e["k"] == "prof"]
    assert prof and prof[-1].get("laps_h", 0) > 0 and prof[-1].get("x", 0) > 0, prof[-1:]
    assert any(e["k"] == "test" for e in ev), log[-2000:]
    assert not line.get("frontier") and line.get("ms"), ("a finished champion lap replaces the frontier line", line)
    st = [e for e in ev if e["k"] == "start"][0]["cfg"]                # secrets never reach events.jsonl
    assert st["discord_webhook"] == "***" and st["github_token"] == "***", st
    assert "SECRET" not in json.dumps(ev)
    laps = [e for e in ev if e["k"] == "lap"]                          # risk laps: about 25 % of the non-greedy laps
    risk = [e for e in laps if e.get("risk")]
    assert risk and not any(e.get("greedy") for e in risk), (len(risk), len(laps))
    assert 0.1 < len(risk) / max(1, sum(not e.get("greedy") for e in laps)) < 0.45, (len(risk), len(laps))
    assert "risk laps (best-half outcomes)" in log, log[-2000:]


@test
def prof_line_shows_laps_per_hour():
    line = T.prof_line({"x": 12.0, "steps_s": 240, "laps_h": 3600, "car_ms": {"tick": 1, "obs": 1, "env": 1, "wait": 1}})
    assert "3600 laps/hour" in line and "12.0x real time" in line, line


# --- Task 4 ---------------------------------------------------------------------------------------------------
@test
def falls_paid_in_full_for_iqn2():
    e1, _ = env_for("iqn", run="f1")
    e2, _ = env_for("iqn2", run="f2")
    k = e1.ticks / 100.0
    assert e1._paid_dp(-50.0, 100.0) == -10.0 and e2._paid_dp(-50.0, 100.0) == -50.0
    assert e1._paid_dp(230 * k, 230.0) == 230 * k                      # 828 km/h: every metre driven is paid
    assert e1._paid_dp(99.0, 230.0) > e1._paid_dp(99.0, 200.0) > e1._paid_dp(99.0, 0.0) == 5.0   # catching up: faster pays more
    assert e2.cut_behind == 0.0 and e1.cut_behind > 0
    e1.close(); e2.close()


@test
def iqn2_rewards_frozen():
    import iqn
    rd = TMP / "runs" / "rw"
    rd.mkdir(parents=True, exist_ok=True)
    iqn.freeze_iqn2_rewards(rd)
    d = json.loads((rd / "rewards.json").read_text())
    w = d["weights"]
    assert d["preset"] == "iqn2"
    assert w["ghost_weight"] == 0 and w["w_hit"] == 0
    assert all(w[k] == 0 for k in cfgmod.LEGACY_TERMS), {k: w[k] for k in cfgmod.LEGACY_TERMS if w[k]}
    assert w["w_progress"] == cfgmod.WEIGHTS["w_progress"][0] and w["w_finish"] > 0
    (rd / "rewards.json").write_text(json.dumps({"preset": "mine", "weights": {"w_progress": 1}}))
    iqn.freeze_iqn2_rewards(rd)                                       # never overwrites an existing run's weights
    assert json.loads((rd / "rewards.json").read_text())["preset"] == "mine"
    c = iqn.iqn2_rules(mkcfg(algo="iqn2"))
    assert c["sec_fallback"] is False and c["own_line_s"] == 0 and c["cut_behind_s"] == 0


# --- Task 5 ---------------------------------------------------------------------------------------------------
def drive_lap(env, steps=10 ** 6):
    obs, _ = env.reset()
    for _ in range(steps):
        obs, r, term, trunc, info = env.step(np.array([1, 0]))          # straight, full gas
        if term or trunc:
            return info
    return None


@test
def frontier_written_and_line_from_it():
    env, cfg = env_for("iqn2", run="fr", max_lap_seconds=5)
    rd = env.run_dir
    info = drive_lap(env)
    assert info["end"] == "timeout" and not info["finished"], info
    fr = json.loads((rd / "frontier_actions.json").read_text())
    assert fr["s"] > 100 and len(fr["acts"]) > 50, (fr["s"], len(fr["acts"]))
    assert (rd / "centerline.npy").exists(), "no line from the furthest drive"
    assert json.loads((rd / "centerline.json").read_text()).get("frontier")
    env.close()


@test
def frontier_starts_before_any_finish():
    env, cfg = env_for("iqn2", run="fs", max_lap_seconds=5)
    rd = env.run_dir
    drive_lap(env)
    s0 = json.loads((rd / "frontier_actions.json").read_text())
    assert env.mid_p == cfg["frontier_p"]
    env.mid_p = 1.0                                       # every lap from a start point
    env.np_random = np.random.default_rng(0)
    obs, _ = env.reset()
    assert env.starts, "no start points from the frontier drive"
    assert env.start_i is not None
    env.mid_p = 1.0
    env._pick_start = lambda: len(env.starts) - 1
    info = drive_lap(env)                                 # the last start point: further than the first lap
    s1 = json.loads((rd / "frontier_actions.json").read_text())
    assert s1["s"] > s0["s"] + 20, (s0["s"], s1["s"])
    assert len(s1["acts"]) > len(s0["acts"]), "frontier actions must include the start point's prefix"
    env.close()


@test
def iqn_writes_no_frontier():
    env, cfg = env_for("iqn", run="nf", max_lap_seconds=5)
    drive_lap(env)
    assert not (env.run_dir / "frontier_actions.json").exists()
    env.close()


# --- Task 7 ---------------------------------------------------------------------------------------------------
@test
def ab_metrics_from_events():
    import cli
    ev = [{"k": "start", "t": 100.0},
          {"k": "lap", "t": 110.0, "ms": None, "mid": 0, "ast": {"s": 300.0}},
          {"k": "lap", "t": 150.0, "ms": None, "mid": 1, "ast": {"s": 900.0}},        # mid starts don't count
          {"k": "lap", "t": 160.0, "ms": 15000, "mid": 0, "ast": {"s": 1000.0}},
          {"k": "test", "t": 190.0, "ms": 14000},
          {"k": "lap", "t": 250.0, "ms": 13000, "mid": 0, "ast": {"s": 1000.0}}]
    m = cli.ab_metrics(ev, [30, 60, 120])
    assert m == [{"at_s": 30, "best_s": None, "furthest_m": 300.0, "closest_m": None},
                 {"at_s": 60, "best_s": 15.0, "furthest_m": 1000.0, "closest_m": None},
                 {"at_s": 120, "best_s": 14.0, "furthest_m": 1000.0, "closest_m": None}], m


@test
def ab_end_to_end():
    import subprocess
    d = Path(tempfile.mkdtemp(prefix="tmai_ab_"))
    for f in REPO.glob("*.py"):
        shutil.copy(f, d)
    (d / "config.json").write_text(json.dumps({"map": "x", "run": "s", "envs": 2, "test_every_laps": 3,
                                               "iqn_buffer": 20000}))
    env = dict(os.environ, PYTHONPATH=str(REPO / "tests"), TMAI_IQN_WARMUP="2000")
    p = subprocess.run([sys.executable, "-u", "tm_ai.py", "ab", "--maps", "x", "--minutes", "0.5"], cwd=d, env=env,
                       capture_output=True, text=True, timeout=600)
    out = p.stdout + p.stderr
    reps = list((d / "runs" / "_ab").glob("ab_*.json"))
    rep = json.loads(reps[0].read_text()) if reps else {}
    shutil.rmtree(d, ignore_errors=True)
    assert p.returncode == 0, out[-2000:]
    assert set(rep["maps"]["x"]) == {"iqn", "iqn2"}, rep
    assert all(len(v) == 3 for v in rep["maps"]["x"].values())
    assert "iqn2" in out and "closest to finish" in out


# --- Task 8 ---------------------------------------------------------------------------------------------------
@test
def dashboard_has_iqn2_settings():
    import re
    html = (REPO / "dashboard.html").read_text(encoding="utf-8")
    sec = html[html.index("SECTIONS"):]
    for k in ("cam_w", "cam_h", "cam_fov", "iqn2_actions", "frontier_p"):
        assert re.search(r"\b" + k + r":\[", html), f"{k} missing from F"
        assert f"'{k}'" in sec, f"{k} missing from SECTIONS"
    assert "['iqn2'," in html, "algorithm option iqn2 missing"
    assert "=='iqn'" not in html.split("function iqnUi")[1].split("}")[0], "IQN settings must show for iqn2 too"


# --- Final review fixes ---------------------------------------------------------------------------------------
@test
def fix_algo_switch_refused():
    import iqn, torch
    rd = TMP / "runs" / "sw"
    rd.mkdir(parents=True, exist_ok=True)
    assert iqn.algo_conflict(mkcfg(algo="iqn2", run="sw"), rd) is None            # fresh folder: fine
    (rd / "latest.pt").write_bytes(b"x")
    (rd / "iqn.json").write_text(json.dumps({"n_in": 10, "n_act": 63}))
    assert "IQN v2" in (iqn.algo_conflict(mkcfg(algo="iqn2", run="sw"), rd) or "")
    assert iqn.algo_conflict(mkcfg(algo="iqn", run="sw"), rd) is None
    (rd / "iqn.json").write_text(json.dumps({"n_in": 10, "n_act": 12, "net": {"arch": "iqn2", "cam": [32, 8]}}))
    assert iqn.algo_conflict(mkcfg(algo="iqn", run="sw"), rd)
    assert iqn.algo_conflict(mkcfg(algo="iqn2", run="sw"), rd) is None
    assert not (rd / "rewards.json").exists()


@test
def fix_resume_keeps_camera():
    import iqn
    rd = TMP / "runs" / "cam"
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "latest.pt").write_bytes(b"x")
    (rd / "iqn.json").write_text(json.dumps({"n_in": 10, "n_act": 12, "levels": 3, "modes": 4,
                                             "net": {"arch": "iqn2", "cam": [16, 16], "fov": 90.0, "n_float": 5}}))
    c = iqn.layout_cfg(mkcfg(algo="iqn2", run="cam", cam_w=32, cam_h=8, cam_fov=120), rd, quiet=True)
    assert (c["cam_w"], c["cam_h"], c["cam_fov"]) == (16, 16, 90.0), (c["cam_w"], c["cam_h"], c["cam_fov"])


@test
def fix_frontier_path_drops_fall_loops():
    import env as E
    up = [[0.0, 0.0, z] for z in np.arange(0, 100, 1.0)]
    fall = [[0.0, 0.0, z] for z in np.arange(100, 50, -1.0)]          # slid / fell back 50 m
    again = [[0.0, 0.0, z] for z in np.arange(50, 151, 1.0)]
    p = E.cut_loops(np.array(up + fall + again))
    length = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    assert length < 160.0, length
    assert p[-1][2] == 150.0 and p[0][2] == 0.0


@test
def fix_frontier_remeasured_on_new_line():
    env, cfg = env_for("iqn2", run="rm", max_lap_seconds=5)
    rd = env.run_dir
    (rd / "frontier_actions.json").write_text(json.dumps(
        {"s": 99999.0, "acts": [[0, 0]] * 5, "ticks": 5, "line": "stale", "end": [0.0, 0.0, 10.0], "taken": 0}))
    drive_lap(env)
    fr = json.loads((rd / "frontier_actions.json").read_text())
    assert fr["s"] < 99999.0 and len(fr["acts"]) > 5, fr["s"]


@test
def fix_frontier_rebuild_rate_limited():
    env, cfg = env_for("iqn2", run="rl", max_lap_seconds=5)
    rd = env.run_dir
    drive_lap(env)
    env.reset()
    assert env.starts
    snap0 = env.starts[0]["snap"]
    fr = json.loads((rd / "frontier_actions.json").read_text())
    fr["s"] += 50.0
    (rd / "frontier_actions.json").write_text(json.dumps(fr))
    env.reset()
    assert env.starts[0]["snap"] is snap0, "frontier start points rebuilt within the rate limit"
    env._fr_built = 0.0
    env.reset()
    assert env.starts[0]["snap"] is not snap0


@test
def fix_write_json_private_tmp():
    p = TMP / "runs" / "w.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    os.makedirs(f"{p}.tmp", exist_ok=True)                 # the old shared temp name is unusable
    T.write_json(p, {"a": 1})
    assert json.loads(p.read_text()) == {"a": 1}
    T.save_npy(TMP / "runs" / "w.npy", np.zeros(3))
    assert np.load(TMP / "runs" / "w.npy").shape == (3,)


@test
def fix_camera_has_own_vocab():
    env, cfg = env_for("iqn2", run="voc")
    v = env._cam_surf(np.array([True, False]), np.array([9999, 5]))
    assert v[0] > 0 and v[1] == 0.0
    d = json.loads((TMP / "runs" / "_materials.json").read_text())
    assert "9999" in d.get("camera", {}) and "9999" not in d.get("material", {}), d
    env.close()


@test
def fix_lap_reports_closest_to_finish():
    import cli
    env, cfg = env_for("iqn2", run="df", max_lap_seconds=5)
    info = drive_lap(env)
    assert 0 < info["ast"]["dfin"] < 1000, info["ast"]
    ev = [{"k": "start", "t": 0.0}, {"k": "lap", "t": 5.0, "mid": 0, "ast": {"s": 10.0, "dfin": 400.0}},
          {"k": "lap", "t": 6.0, "mid": 1, "ast": {"s": 10.0, "dfin": 5.0}}]
    assert cli.ab_metrics(ev, [10])[0]["closest_m"] == 400.0
    env.close()


@test
def fix_start_points_logged_once():
    import env as E
    msgs = []
    old = E.say
    E.say = lambda m, *a, **k: msgs.append(m)
    try:
        rd = TMP / "runs" / "lg"
        rd.mkdir(parents=True, exist_ok=True)
        acts = [[0, 0]] * 200
        (rd / "champion_actions.json").write_text(json.dumps({"ms": 14000, "acts": acts, "ticks": 5}))
        (rd / "best.json").write_text(json.dumps({"champion_ms": 14000}))
        for _ in range(2):
            e, _ = env_for("iqn", run="lg")
            e.reset()
            e.close()
    finally:
        E.say = old
    n = sum("mid-track start points built" in m for m in msgs)
    assert n == 1, msgs


@test
def fix_old_runs_identical_to_base():
    """PPO and IQN envs give exactly the observations / rewards of the base commit (5cbb58e) for the same drive.
    Retired 2026-12-13: on Windows its tar step always failed, and since 5cbb58e the DEFAULTS changed on purpose
    (start shake, gas+brake, analog steering...), so a default-config drive differs by design (154 vs 221 PPO rows).
    Resume safety is covered by the per-feature tests (e.g. test_iqn_net classic_unchanged, test_iqn_learner)."""
    print("SKIP fix_old_runs_identical_to_base (retired: defaults changed since 5cbb58e on purpose)")
    return
    import subprocess
    base = Path(tempfile.mkdtemp(prefix="tmai_base_"))
    import io, zipfile                                         # zip, not tar: Windows tar can't take "C:" paths
    zipfile.ZipFile(io.BytesIO(subprocess.run(["git", "-C", str(REPO), "archive", "--format=zip", "5cbb58e"],
                                              capture_output=True, check=True).stdout)).extractall(base)
    script = r"""
import json, sys, numpy as np
sys.path[:0] = [sys.argv[2], '.']
import config as cfgmod, tm_ai as T
out = {}
for algo in ("ppo", "iqn"):
    cfg = cfgmod.coerce(dict(cfgmod.DEFAULTS, map="x", run="o_" + algo, envs=1, algo=algo, max_lap_seconds=20))
    rd = cfgmod.run_dir(cfg)
    if algo == "iqn":
        import iqn; cfg = iqn.layout_cfg(cfg, rd, quiet=True)
    env = T.TMEnv(cfg, rd)
    rows = []
    for lap in range(3):
        if lap == 1:
            T.write_json(rd / "champion_actions.json", {"ms": 14000, "acts": [[0, 0]] * 300, "ticks": 5})
            T.write_json(rd / "best.json", {"champion_ms": 14000})
            env.mid_p = 1.0
        obs, _ = env.reset(seed=7)
        rows.append([round(float(x), 5) for x in obs])
        for k in range(400):
            a = np.array([0.3, k % 3]) if env.analog else np.array([10, k % 3])
            obs, r, te, tr, info = env.step(a)
            rows.append([round(float(r), 6)] + [round(float(x), 5) for x in obs])
            if te or tr:
                break
    out[algo] = rows
print(json.dumps(out))
"""
    res = {}
    for name, code in (("base", base), ("head", REPO)):
        d = Path(tempfile.mkdtemp(prefix=f"tmai_{name}_"))
        for f in Path(code).glob("*.py"):
            shutil.copy(f, d)
        (d / "config.json").write_text(json.dumps({"map": "x", "run": "t"}))
        (d / "s.py").write_text(script)
        p = subprocess.run([sys.executable, "s.py", "x", str(REPO / "tests")], cwd=d, capture_output=True,
                           text=True, timeout=300)
        assert p.returncode == 0, p.stderr[-1500:]
        res[name] = json.loads(p.stdout.strip().splitlines()[-1])
        shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(base, ignore_errors=True)
    for algo in ("ppo", "iqn"):
        a, b = res["base"][algo], res["head"][algo]
        assert len(a) == len(b), (algo, len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b)):
            assert x == y, (algo, i, [j for j, (u, v) in enumerate(zip(x, y)) if u != v][:5])

# --- caelid_3 fixes -------------------------------------------------------------------------------------------
def frozen_progress(env, at):
    """Line progress stops growing at `at` m while the car keeps driving (lost next to the track)."""
    orig = env._progress
    env._progress = lambda pos, taken: min(orig(pos, taken), at)


def drive_steps(env, mode=0, steps=10 ** 6):
    for n in range(1, steps + 1):
        obs, r, term, trunc, info = env.step(np.array([0, mode]))
        if term or trunc:
            return n, r, term, trunc, info
    return steps, None, False, False, None


@test
def no_progress_ends_lost_lap():
    for algo in ("ppo", "iqn", "iqn2"):
        env, cfg = env_for(algo, run="np_" + algo, max_lap_seconds=60)
        env.reset()
        frozen_progress(env, 300.0)
        n, r, term, trunc, info = drive_steps(env)
        assert info["end"] == "stuck" and term and not trunc, (algo, info["end"])
        assert info["ast"]["why"] == "no progress", (algo, info["ast"])
        assert info["ast"]["dp4"] < 5.0 and r < 0, (algo, info["ast"], r)
        assert info["tick"] < 2000, (algo, info["tick"], "should end ~4 s after the progress stopped")
        env.close()


@test
def no_progress_not_on_normal_laps_or_after_spawn():
    env, cfg = env_for("iqn2", run="np_ok", max_lap_seconds=60)
    env.reset()
    n, r, term, trunc, info = drive_steps(env)                       # straight, full gas: finishes
    assert info["finished"] and info["ast"]["why"] == "", info
    # frozen from the spawn: may only end after a full 4 s window
    env.mid_p = 0.0                                                  # a start from the line, not a practice start
    env.reset()
    assert env.start_i is None
    frozen_progress(env, 0.0)
    n, r, term, trunc, info = drive_steps(env)
    assert info["ast"]["why"] == "no progress" and n >= env.np_n, (n, env.np_n, info["ast"])
    env.close()
    # mid-track start (race tick already high): same 4 s grace from the start point
    env, cfg = env_for("iqn2", run="np_mid", max_lap_seconds=60)
    drive_lap(env)
    env.mid_p = 1.0
    env.np_random = np.random.default_rng(0)
    env.reset()
    assert env.start_i is not None and env._tick > 300, (env.start_i, env._tick)
    s0 = env._s
    frozen_progress(env, s0)
    n, r, term, trunc, info = drive_steps(env)
    assert info["ast"]["why"] == "no progress" and n >= env.np_n, (n, env.np_n, info["ast"])
    env.close()


@test
def timeout_is_not_terminal():
    import iqn
    env, cfg = env_for("iqn2", run="to", max_lap_seconds=3)
    env.reset()
    n, r, term, trunc, info = drive_steps(env)
    assert info["end"] == "timeout" and trunc and not term, info["end"]
    assert info["ast"]["why"] == "lap limit" and info["ast"]["dp4"] > 5, info["ast"]
    env.close()
    # what the car process adds (cars.car_worker) -> replay end code
    assert iqn.end_code({"TimeLimit.truncated": bool(trunc and not term), "finished": False}) == 0
    assert iqn.end_code({"TimeLimit.truncated": False, "finished": True}) == 1
    assert iqn.end_code({"TimeLimit.truncated": False, "finished": False, "end": "stuck"}) == 2
    # learner target: a lap-limit sample bootstraps, a stuck one doesn't and pays the time cost
    r_ = np.ones((2, iqn.N_STEP), np.float32)
    k, end, c, tau = np.array([2, 2]), np.array([0, 2]), np.array([0.02, 0.02]), np.array([50, 50])
    R, boot, gk, left2 = iqn.nstep_target(r_, k, end, c, tau, 0.999, 200)
    assert boot[0] and not boot[1] and gk[0] == 0.999 ** 2 and gk[1] == 0, (boot, gk)
    assert abs(R[1] - (R[0] - 0.02 * 48)) < 1e-6, R


@test
def gamma_capped():
    import iqn
    assert iqn.gamma_at(mkcfg(algo="iqn2"), 10 ** 9) == 0.999
    assert iqn.gamma_at(mkcfg(algo="iqn2", iqn_gamma_max=1.0), 10 ** 9) == 1.0
    assert iqn.gamma_at(mkcfg(algo="iqn2"), 0) == 0.999
    assert mkcfg(iqn_gamma_max=0.5)["iqn_gamma_max"] == 0.99


@test
def secrets_redacted():
    c = mkcfg(discord_webhook="https://x/y", github_token="tok")
    red = T.redact(c)
    assert red["discord_webhook"] == "***" and red["github_token"] == "***"
    assert red["map"] == c["map"] and red["envs"] == c["envs"]
    assert T.redact(mkcfg())["github_token"] == ""                    # empty stays empty


@test
def starts_focus_failing_section():
    """caelid_3: section 9 (CP9 -> finish) failed 99 %; its practice start sits 2.8 s before CP9."""
    env, cfg = env_for("iqn2", run="sf")
    rates = [0.0, 0.015, 0.02, 0.06, 0.0, 0.01, 0.01, 0.12, 0.08, 0.99]
    taken = [0, 1, 2, 2, 3, 4, 5, 6, 6, 7, 8, 0, 2, 3, 5, 6, 7]            # champion starts + PB starts
    env.starts = [{"taken": t, "s": 250.0 * i + (5 if i > 10 else 0)} for i, t in enumerate(taken)]
    env.starts[-1]["s"] = 9e3                                            # sort order: PB starts interleaved
    hard = 10                                                            # the cp-8 start right before CP9
    env.starts[hard]["s"] = 1e4
    env._starts_line = env._line_m                                       # their places are known already
    n = len(env.starts)
    env.tloss = np.random.default_rng(1).uniform(0, 1, n)
    env.np_random = np.random.default_rng(0)

    def share():
        env.fails = np.zeros(n)
        env.fails[hard] = 5.0
        cnt = np.zeros(n)
        for _ in range(4000):
            env.fails[:] = 0
            env.fails[hard] = 5.0
            env.tloss = np.random.default_rng(1).uniform(0, 1, n)
            cnt[env._pick_start()] += 1
        return cnt[hard] / cnt.sum()
    env.sec_rate = []
    before = share()
    env.sec_rate = rates
    after = share()
    print(f"    hard start share: {before:.0%} without section rates -> {after:.0%} with")
    assert after > before + 0.08 and after > 0.3, (before, after)
    env.close()


@test
def double_q_target():
    """caelid_5 (84 actions): the online net picks the bootstrap action, the target net values it with fresh taus."""
    import torch, iqn

    class Fixed(torch.nn.Module):                     # quantiles = fixed value per action (+ optional noise)
        def __init__(self, vals, noise=0.0):
            super().__init__()
            self.vals, self.noise = torch.tensor(vals, dtype=torch.float32), noise

        def forward(self, x, taus):
            b, n = taus.shape
            return self.vals.expand(b, n, -1) + self.noise * torch.randn(b, n, len(self.vals))

        def prefer(self, x, taus):
            return self(x, taus).mean(1)

        def taken(self, x, taus, ac):
            return self(x, taus)[torch.arange(len(ac)), :, ac]
    x2 = torch.zeros(4, 3)
    z = iqn.boot_z(Fixed([5.0, 1.0, 0.0]), Fixed([2.0, 9.0, 0.0]), x2)
    assert z.shape == (4, iqn.N_Q) and torch.allclose(z, torch.full_like(z, 2.0)), z   # net picks 0, tgt values it
    # 84 actions all truly worth 0, noisy estimates: picking + valuing with the same sample is biased up, this isn't
    torch.manual_seed(0)
    a, b = Fixed([0.0] * 84, 3.0), Fixed([0.0] * 84, 3.0)
    x = torch.zeros(4096, 3)
    zt = b(x, torch.rand(4096, iqn.N_Q))
    old = zt.gather(2, zt.mean(1).argmax(1)[:, None, None].expand(-1, iqn.N_Q, 1)).mean().item()
    new = iqn.boot_z(a, b, x).mean().item()
    print(f"    noise-only bootstrap value: old {old:.2f}, double-Q {new:.2f} (true 0)")
    assert old > 2.0 and abs(new) < 0.1, (old, new)


@test
def factored_head_shares_steering_and_throttle():
    import torch, iqn
    spec = {"arch": "iqn2", "cam": [4, 2], "n_float": 10, "head": "factored", "modes": 4}
    n_in = 10 + 2 * 8 + 1
    net = iqn.make_net(spec, n_in, 84)
    assert net.head == "factored" and net.ns == 21
    x, taus = torch.randn(3, n_in), torch.rand(3, 8)
    q = net(x, taus)
    assert q.shape == (3, 8, 84)
    # at the start the per-action part is 0: Q(steer, mode) = V + A_steer + A_mode (minus the mean)
    a = q.view(3, 8, 21, 4)
    d = a[:, :, :, 0] - a[:, :, :, 1]                      # throttle effect is the same for every steering level
    assert torch.allclose(d, d[:, :, :1].expand_as(d), atol=1e-5)
    # learning one (steer, mode) pair moves the same steering level with the other throttle modes too
    opt = torch.optim.SGD(net.parameters(), lr=0.05)
    before = net(x, taus).detach().mean((0, 1)).view(21, 4)
    for _ in range(20):
        loss = -net(x, taus)[:, :, 5 * 4 + 2].mean()          # steer level 5, mode 2
        opt.zero_grad(); loss.backward(); opt.step()
    after = net(x, taus).detach().mean((0, 1)).view(21, 4)
    gain = after - before
    assert gain[5, 0] > gain[7, 0] + 1e-3, gain[:, 0]          # same steering, other throttle: pulled up as well
    # flat nets (runs from before) are unchanged
    flat = iqn.make_net(dict(spec, head="flat"), n_in, 84)
    assert flat.head == "flat" and not hasattr(flat, "adv_s")
    assert iqn.make_net({"arch": "iqn2", "cam": [4, 2], "n_float": 10}, n_in, 84).head == "flat"


@test
def existing_iqn2_runs_keep_flat_head():
    import iqn
    rd = TMP / "runs" / "hd"
    rd.mkdir(parents=True, exist_ok=True)
    cfg = mkcfg(algo="iqn2", run="hd", iqn2_actions="analog")
    assert iqn.layout_cfg(cfg, rd, quiet=True)["_iqn_head"] == "factored"          # new run: shared head
    (rd / "latest.pt").write_bytes(b"x")
    (rd / "iqn.json").write_text(json.dumps({"n_act": 84, "levels": 21, "modes": 4,
                                             "net": {"arch": "iqn2", "cam": [32, 8], "n_float": 605}}))
    assert iqn.layout_cfg(cfg, rd, quiet=True)["_iqn_head"] == "flat"              # caelid_4 / caelid_5 style run
    (rd / "iqn.json").write_text(json.dumps({"n_act": 84, "levels": 21, "modes": 4,
                                             "net": {"arch": "iqn2", "cam": [32, 8], "n_float": 605,
                                                     "head": "factored"}}))
    assert iqn.layout_cfg(dict(cfg, iqn2_head="flat"), rd, quiet=True)["_iqn_head"] == "factored"
    assert mkcfg(iqn2_head="nonsense")["iqn2_head"] == "factored"


@test
def risk_laps_pick_by_best_outcomes():
    import torch, iqn
    # IQNNet.q(lo) samples only taus >= lo
    spec = {"arch": "iqn2", "cam": [4, 2], "n_float": 10}
    net = iqn.make_net(spec, 10 + 2 * 8 + 1, 12)
    seen = []
    orig = type(net).forward
    type(net).forward = lambda self, x, taus: (seen.append(taus.min().item()), orig(self, x, taus))[1]
    try:
        net.q(torch.randn(2, 27), lo=0.5)
        net.q(torch.randn(2, 27))
    finally:
        type(net).forward = orig
    assert seen[0] >= 0.5 and seen[1] < 0.5, seen

    # action 0: safe (always 1.0); action 1: risky (0 in the bad half, 1.6 in the good half) -> mean 0.8
    class Fake:
        def q(self, x, k=32, lo=0.0):
            t = lo + (1 - lo) * torch.linspace(0.01, 0.99, k)
            z = torch.stack([torch.ones(k), torch.where(t < 0.5, 0.0, 1.6)], 1)
            return z.mean(0).repeat(x.shape[0], 1)
    rng = np.random.default_rng(0)
    obs = np.zeros((3, 4), np.float32)
    a = iqn.choose(Fake(), obs, 0.0, 0.0, rng, greedy=[False, True, False], risk=[True, False, False])
    assert list(a) == [1, 0, 0], a                    # only the risk lap row takes the risky line
    assert list(iqn.choose(Fake(), obs, 0.0, 0.0, rng)) == [0, 0, 0]   # champion tests / no risk: unchanged
    assert mkcfg(iqn_risk_laps=3)["iqn_risk_laps"] == 1.0 and mkcfg()["iqn_risk_laps"] == 0.25


# --- Linesight learning rules (iqn_horizon etc.) ------------------------------------------------------------------
@test
def horizon_minirace_terminal():
    import iqn
    r_ = np.ones((3, iqn.N_STEP), np.float32)
    k, end, c = np.array([3, 3, 3]), np.array([0, 0, 2]), np.array([0.02, 0.02, 0.02])
    tau, H, g = np.array([2, 50, 2]), 140, 0.999
    # Linesight: the mini-race ends after 2 of the 3 steps -> terminal, 2 rewards, no bootstrap
    R, boot, gk, left2 = iqn.nstep_target(r_, k, end, c, tau, g, H, "minirace")
    assert not boot[0] and gk[0] == 0 and abs(R[0] - (1 + g)) < 1e-6, (R, boot, gk)
    assert boot[1] and abs(gk[1] - g ** 3) < 1e-9 and left2[1] == 47 and abs(R[1] - (1 + g + g * g)) < 1e-6
    assert not boot[2] and abs(R[2] - (1 + g)) < 1e-6                      # failed at the mini-race end: no cost left
    # bootstrap (runs from before): the same sample takes all 3 steps and bootstraps with a full mini-race left
    R, boot, gk, left2 = iqn.nstep_target(r_, k, end, c, tau, g, H)
    assert boot[0] and left2[0] == H and abs(R[0] - (1 + g + g * g)) < 1e-6, (R, boot, left2)


@test
def nongreedy_cut():
    import iqn
    w = [(0, 0, 1.0, False), (1, 0, 1.0, True), (2, 0, 1.0, False)]
    assert iqn.cut_steps(w, True) == 2 and iqn.cut_steps(w, False) == 3     # own step may be random
    assert iqn.cut_steps(w[:1], True) == 1
    assert iqn.cut_steps([(0, 0, 1.0, True), (1, 0, 1.0, False), (2, 0, 1.0, True)], True) == 1

    class Fake:
        def q(self, x, k=32, lo=0.0):
            import torch
            return torch.tensor([[1.0, 0.0, 0.5, 0.2, 0.1, 0.0]]).repeat(x.shape[0], 1)
    iqn.NM[0] = 3
    rng, ng, rnd = np.random.default_rng(0), [], []
    a = iqn.choose(Fake(), np.zeros((200, 4), np.float32), 1.0, 0.0, rng, rnd=rnd, ng=ng)
    assert ng == [bool(x != 0) for x in a] and all(rnd), "epsilon picks of the argmax still count as greedy"
    ng = []
    iqn.choose(Fake(), np.zeros((2, 4), np.float32), 1.0, 0.0, rng, greedy=[True, True], ng=ng)
    assert ng == [False, False]


@test
def time_left_sampling():
    import iqn
    H, n = 140, 400000
    np.random.seed(1)
    old = np.random.randint(1, H + 1, 1000)
    np.random.seed(1)
    assert np.array_equal(iqn.sample_tau(H, 1000), old)                   # older runs: exactly as before
    t = iqn.sample_tau(H, n, True)
    assert t.min() >= 1 and t.max() <= H
    f = np.bincount(t, minlength=H + 1) / n
    span = H + iqn.OS_MAX - (-iqn.OS_LONG + iqn.OS_MAX)                      # 180 equally likely draws
    assert abs(f[H] - 11 / span) < 0.004, f[H]                             # a full mini-race ahead: 11 / 180
    assert abs(f[H - 10] - 2 / span) < 0.002 and abs(f[H - 60] - 1 / span) < 0.002, (f[H - 10], f[H - 60])


@test
def linesight_rules_new_runs_only():
    import iqn
    rd = TMP / "runs" / "ls"
    rd.mkdir(parents=True, exist_ok=True)
    for algo in ("iqn", "iqn2"):
        c = iqn.layout_cfg(mkcfg(algo=algo, run="ls"), rd, quiet=True)
        assert (c["_iqn_horizon"], c["_iqn_cut"], c["_iqn_tleft"], c["_iqn_spawn_greedy"]) == (
            "minirace", True, "linesight", True), c
        assert iqn.gamma_at(c, 10 ** 9) == 1.0 and iqn.gamma_at(c, 0) == 0.999      # gamma max not used
    c = iqn.layout_cfg(mkcfg(algo="iqn", run="ls", iqn_horizon="bootstrap"), rd, quiet=True)
    assert c["_iqn_horizon"] == "bootstrap" and iqn.gamma_at(c, 10 ** 9) == 0.999
    (rd / "latest.pt").write_bytes(b"x")                                     # caelid_6-style run: keeps everything
    (rd / "iqn.json").write_text(json.dumps({"n_act": 123, "levels": 41, "modes": 3, "per": True, "greedy": 0.2}))
    c = iqn.layout_cfg(mkcfg(algo="iqn", run="ls"), rd, quiet=True)
    assert (c["_iqn_horizon"], c["_iqn_cut"], c["_iqn_tleft"], c["_iqn_spawn_greedy"]) == (
        "bootstrap", False, "uniform", False), c
    assert iqn.gamma_at(c, 10 ** 9) == 0.999
    assert mkcfg(iqn_horizon="x")["iqn_horizon"] == "minirace" and cfgmod.DEFAULTS["iqn_horizon"] == "minirace"
    assert (cfgmod.DEFAULTS["iqn_eps_mid_steps"], cfgmod.DEFAULTS["iqn_eps_end_steps"]) == (300000, 3000000)


@test
def greedy_laps_start_at_spawn():
    env, cfg = env_for("iqn2", run="sp", max_lap_seconds=5)
    drive_lap(env)
    env.mid_p = 1.0
    env.np_random = np.random.default_rng(0)
    env.reset()
    assert env.starts and env.start_i is not None
    env.spawn_next = True                                 # the car process sets this for an exploitation lap
    env.reset()
    assert env.start_i is None, "exploitation lap must start at the spawn"
    env.spawn_next = False
    env.reset()
    assert env.start_i is not None
    env.close()


@test
def blowup_guard():
    import iqn
    assert mkcfg()["iqn_blowup_guard"] is True
    early = [0.6, 0.8, 1.2, 0.7, 0.9, 1.0, 0.65, 0.75, 1.1, 0.8]
    assert iqn.blowup(early, 21.8) and not iqn.blowup(early, 1.5)
    late = [0.33, 0.35, 0.42, 0.38, 0.36, 0.4, 0.34, 0.37, 0.41, 0.39, 0.35]
    assert iqn.blowup(late, 0.92) and iqn.blowup(late, 1.9)   # caelid_12 late: 0.42 -> 0.92 -> 1.9
    healthy = [0.2, 0.35, 0.25, 0.3, 0.22, 0.33, 0.28, 0.31, 0.24, 0.27]
    assert not any(iqn.blowup(healthy, x) for x in (0.2, 0.35, 0.45))
    assert not iqn.blowup(late[:9], 5.0)                 # fewer than 10 windows: no verdict
    pm = 50.0                                             # PER new-sample priority forgets an old spike
    for _ in range(5000):
        pm = max(0.999 * pm, 0.8)
    assert pm == 0.8


@test
def iqn_ema_driver():
    import torch, iqn
    assert mkcfg()["iqn_ema"] == 0 and mkcfg(iqn_ema=0.998)["iqn_ema"] == 0.998 and mkcfg(iqn_ema=0.5)["iqn_ema"] == 0.9 and mkcfg(iqn_ema=-1)["iqn_ema"] == 0
    net, ema = iqn.make_net(None, 10, 4), iqn.make_net(None, 10, 4)
    assert not iqn.ema_init(ema, net)                      # old checkpoint without "ema": start from net
    with torch.no_grad():
        for p in net.parameters():
            p.add_(1.0)
        for b in net.buffers():
            if b.is_floating_point():
                b.add_(3.0)
    pp = iqn.ema_pairs(ema, net)
    for _ in range(3000):
        iqn.ema_update(pp, 0.998)
    iqn.ema_sync(ema, net)
    for a, b in zip(ema.parameters(), net.parameters()):
        assert torch.allclose(a, b, atol=0.01), (a - b).abs().max()
    for a, b in zip(ema.buffers(), net.buffers()):
        assert torch.equal(a, b)
    e2 = iqn.make_net(None, 10, 4)
    assert iqn.ema_init(e2, iqn.make_net(None, 10, 4), ema.state_dict())   # checkpoint with "ema": restored
    for a, b in zip(e2.state_dict().values(), ema.state_dict().values()):
        assert torch.equal(a, b)


@test
def resume_fill_gate():
    import iqn
    c = mkcfg(algo="iqn")
    assert c["iqn_resume_fill"] == 100000
    assert mkcfg(iqn_resume_fill=-5)["iqn_resume_fill"] == 0 and mkcfg(iqn_resume_fill=9e9)["iqn_resume_fill"] == 2000000
    W = iqn.WARMUP
    assert not iqn.learn_ready(W - 1, False, c) and iqn.learn_ready(W, False, c)
    assert not iqn.learn_ready(max(W, 99999), True, c) and iqn.learn_ready(100000, True, c)
    small = dict(c, iqn_buffer=50000)
    assert iqn.learn_ready(max(W, 50000), True, small)          # capped at the replay size
    assert iqn.learn_ready(W, True, dict(c, iqn_resume_fill=0))  # 0 = old behaviour


@test
def mr_end_growing_minirace():
    import iqn
    c = dict(mkcfg(algo="iqn", run="mrg", minirace_s=5.0), _iqn_horizon="minirace", _iqn_mr_end=8.0)
    st = lambda sec: int(round(sec * 100 / c["ticks_per_step"]))
    assert iqn.mr_len(c, 0) == (st(5), st(8)), iqn.mr_len(c, 0)
    assert iqn.mr_len(c, 4.5e6) == (st(6.5), st(8)), iqn.mr_len(c, 4.5e6)
    assert iqn.mr_len(c, 7e6) == (st(8), st(8))
    assert abs(iqn.act_frac(c, 0) - st(5) / st(8)) < 1e-9 and iqn.act_frac(c, 7e6) == 1.0
    # new run stores the setting; old iqn.json without mr_end keeps the fixed mini-race
    rd = TMP / "runs" / "mrg"
    rd.mkdir(parents=True, exist_ok=True)
    assert iqn.layout_cfg(mkcfg(algo="iqn", run="mrg", iqn_minirace_end_s=8.0), rd, quiet=True)["_iqn_mr_end"] == 8.0
    (rd / "latest.pt").write_bytes(b"x")
    (rd / "iqn.json").write_text(json.dumps({"n_in": 10, "n_act": 63, "levels": 21, "modes": 3,
                                             "horizon": "minirace"}))
    o = iqn.layout_cfg(mkcfg(algo="iqn", run="mrg", minirace_s=5.0), rd, quiet=True)
    assert o["_iqn_mr_end"] == 0.0 and iqn.mr_len(o, 0) == iqn.mr_len(o, 7e6) == (st(5), st(5))
    assert iqn.act_frac(o, 0) == 1.0
    # learner: tau sampled in H(steps), inputs normalised by H_max
    seen = {}

    class Buf:
        n = 10 ** 6

        def sample_raw(self, b, idx):
            z = np.zeros((b, 4), np.float16)
            return (z, np.zeros(b, np.int64), np.zeros((b, iqn.N_STEP), np.float32), np.full(b, iqn.N_STEP),
                    z, np.zeros(b, np.int64), np.zeros(b, np.float32))

    class Stop(Exception):
        pass

    def fake_boot(net, tgt, x, **kw):
        seen["x2"] = x[:, -1].numpy()
        raise Stop

    def fake_tau(H, b, ls):
        seen["H"] = H
        return np.full(b, H)
    old = iqn.boot_z, iqn.sample_tau
    iqn.boot_z, iqn.sample_tau = fake_boot, fake_tau
    try:
        import threading
        iqn.learn_step(None, None, type("O", (), {"param_groups": []})(), Buf(), threading.Lock(), c, 0, st(5), False,
                       True, "minirace", True, {"ctr": [0, 0, 0, 0]}, "cpu")
    except Stop:
        pass
    finally:
        iqn.boot_z, iqn.sample_tau = old
    assert seen["H"] == st(5), seen
    assert np.allclose(seen["x2"], (st(5) - iqn.N_STEP) / st(8)), seen["x2"][:3]


@test
def iqn_line_bursts():
    import torch
    import iqn
    nm, lv, B = 3, 21, 4
    iqn.NM[0] = nm
    q = np.zeros((B, lv * nm), np.float32)
    best = [10 * nm + 0, 3 * nm + 1, 18 * nm + 0, 0 * nm + 2]
    for i, b in enumerate(best):
        q[i, b] = 1.0
    old = iqn._act_q
    iqn._act_q = lambda net, x, lo, mode: torch.from_numpy(q[:len(x)].copy())
    try:
        obs = np.zeros((B, 5), np.float32)
        # bursts=None == before: same actions, same rng sequence
        r1, r2 = np.random.default_rng(1), np.random.default_rng(1)
        a1 = iqn.choose(None, obs, 0.3, 0.1, r1)
        a2 = iqn.choose(None, obs, 0.3, 0.1, r2, bursts=None)
        assert (a1 == a2).all() and r1.random() == r2.random()
        rz = []                                                        # warm-up (eps above BURST_MAX_EPS): no bursts
        iqn.choose(None, obs, 1.0, 0.0, np.random.default_rng(4), rnd=rz, bursts=iqn.Bursts(B, np.random.default_rng(5), 1.0), rows=[0, 1, 2, 3])
        br = iqn.Bursts(B, np.random.default_rng(2), 1.0)
        rng = np.random.default_rng(3)
        greedy = [False, False, True, False]
        seen, runs = {0: [], 1: [], 3: []}, 0
        for _ in range(3000):
            rnd, ng = [], []
            a = iqn.choose(None, obs, iqn.BURST_MAX_EPS, 0.0, rng, greedy=greedy, rnd=rnd, ng=ng, bursts=br, rows=[0, 1, 2, 3])
            assert a[2] == best[2] and not rnd[2] and not ng[2]           # greedy rows untouched
            for i in (0, 1, 3):
                s, m = divmod(int(a[i]), nm)
                assert 0 <= s < lv and rnd[i] == ng[i]                    # share 1: random steps = burst steps
                if not rnd[i]:                                            # no burst: plain argmax (eps*(1-1) = 0)
                    assert a[i] == best[i]
                    continue
                seen[i].append((s - best[i] // nm, m, br.left[i]))
        for i in (0, 1, 3):
            for (d0, m0, l0), (d1, m1, l1) in zip(seen[i], seen[i][1:]):
                if l1 == l0 - 1:                                          # same burst: constant offset + mode
                    assert d1 == d0 and m1 == m0, (i, d0, d1)
                    runs += 1
        for o in br.off:
            assert o == 0 or 2 <= abs(o) <= max(3, lv // 5)
        assert runs > 100, runs
        br.end(0)
        assert br.left[0] == 0
    finally:
        iqn._act_q = old


@test
def iqn_slide_tries():
    """Held tries: only right at a practice start (in the air: at its landing), never on greedy laps; one steer, brake then gas."""
    import torch
    import iqn
    lv, B, old, nm0 = 41, 5, iqn._act_q, iqn.NM[0]
    try:
        for nm in (4, 3):
            iqn.NM[0] = nm
            q = np.zeros((B, lv * nm), np.float32)
            q[:, 30 * nm] = 1.0                                           # the network steers right on full gas
            iqn._act_q = lambda net, x, lo, mode: torch.from_numpy(q[:len(x)].copy())
            sl = iqn.Slides(B, np.random.default_rng(1), 1.0)
            obs = np.zeros((B, 20), np.float32)
            obs[:, 0], obs[:, 10:14] = 0.5, 1
            obs[1, 10:14], obs[4, 0] = 0, 0                               # car 1 starts in the air, car 4 at the spawn
            for lap in range(50):
                seen = []
                for step in range(40):
                    rnd, ng = [], []
                    a = iqn.choose(None, obs, 0.0, 0.0, np.random.default_rng(0), greedy=[False, False, True, False, False],
                                   rnd=rnd, ng=ng, rows=[0, 1, 2, 3, 4], slides=sl)
                    assert (a[[1, 2, 4]] == 30 * nm).all() and not any(np.array(rnd)[[1, 2, 4]])
                    seen.append(rnd[0])
                n = sum(seen)
                assert 4 <= n <= 30 and all(seen[:n]) and sl.tried == [True, False, False, True, False], (n, sl.tried)
                obs[4, 0] = 0.5                                           # the spawn car is fast later in its lap: no try
                a = iqn.choose(None, obs, 0.0, 0.0, np.random.default_rng(0), rows=[0, 1, 2, 3, 4], slides=sl,
                               greedy=[False, False, True, False, False])
                assert (a == 30 * nm).all()
                obs[4, 0] = 0
                [sl.end(i) for i in range(B)]
            for step in range(12):                                        # car 1 lands after 10 steps: its try starts there
                obs[1, 10:14] = step >= 10
                iqn.choose(None, obs, 0.0, 0.0, np.random.default_rng(0), rows=[0, 1, 2, 3, 4], slides=sl)
                assert sl.tried[1] == (step >= 10), step
            right = []
            for _ in range(500):
                p = [divmod(k, nm) for k in sl.plan(30 * nm, lv * nm)]
                assert 4 <= len(p) <= 30 and len({s for s, _ in p}) == 1
                assert 0 <= p[0][0] < lv and abs(p[0][0] - 20) >= 10, p[0]
                m = [x for _, x in p]
                assert sorted(m, key=lambda x: x == 0) == m and m[0] in (0, 2, nm - 1)
                right.append(p[0][0] > 20)
            assert 0.8 < np.mean(right) < 0.95, np.mean(right)
        assert mkcfg()["iqn_slide_starts"] == 0.3 and mkcfg(iqn_slide_starts=3)["iqn_slide_starts"] == 1.0
    finally:
        iqn._act_q, iqn.NM[0] = old, nm0


@test
def replay_packs_surface_bits():
    """The on/off surface inputs take 1 bit each in the replay and come back exactly, at less than half the RAM."""
    import iqn
    env, cfg = env_for("iqn", run="bits", surf_more=True, recall=True)
    o, _ = env.reset()
    dim, bits = len(o), iqn.bit_cols(cfg)
    assert sum(b - a for a, b in bits) == 544, bits
    buf = iqn.SharedReplay(50, dim, bits=bits)
    try:
        other = iqn.SharedReplay(50, dim, names=buf.names, bits=bits)          # the learner's view of the same memory
        plain = iqn.Replay(50, dim)
        for j in range(70):                                                    # past the end: the oldest are overwritten
            o2, r, term, trunc, _ = env.step([10, 0])
            for a, b in bits:
                assert np.isin(o2[a:b], (0, 1)).all() and o2[a:b].any() == (a < 564)
            for x in (buf, plain):
                x.add(o, 3, [r], 1, o2, 0, 0.06)
            o = o2
        idx = np.array([3, 3, 49, 0])
        for x, y in zip(other.sample_raw(4, idx), plain.sample_raw(4, idx)):
            assert x.dtype == y.dtype and (x == y).all()
        assert iqn.replay_bytes(1, dim, bits) < 0.45 * iqn.replay_bytes(1, dim), iqn.replay_bytes(1, dim, bits)
        other.close()
    finally:
        buf.close()
        env.close()


@test
def replay_fits_ram():
    import iqn
    per = iqn.replay_bytes(1, 622)
    assert 2400 < per < 2600, per
    assert iqn.replay_fit(1200000, 622, avail=8e9) == 1200000                  # 3 GB fits in 8 GB free
    small = iqn.replay_fit(1200000, 622, avail=3e9)                            # 2 GB room after the headroom
    assert 300000 <= small < 1200000 and small * per <= 2e9, small
    assert iqn.replay_fit(1200000, 622, avail=2.2e9) == 470000                  # caelid_11: 2.2 GB free
    assert iqn.replay_fit(1200000, 622, avail=1e9) == 300000                    # never below the old default
    assert iqn.replay_fit(200000, 622, avail=1e9) == 200000                     # a small asked size stays


if __name__ == "__main__":
    want = set(sys.argv[1:])
    bad = 0
    for f in TESTS:
        if want and f.__name__ not in want:
            continue
        try:
            f()
            print("PASS", f.__name__)
        except Exception:
            bad += 1
            print("FAIL", f.__name__)
            traceback.print_exc()
    shutil.rmtree(TMP, ignore_errors=True)
    print("ALL PASSED" if not bad else f"{bad} FAILED")
    sys.exit(1 if bad else 0)
