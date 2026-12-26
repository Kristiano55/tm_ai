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

    # IQN with a PB: the champion's own lap joins the PB's start points, both spread over the whole lap
    (TMP / "pb.txt").write_text("0 accel 1\n")
    cfg = cfgmod.coerce(dict(cfgmod.DEFAULTS, map="x", run="iqn", envs=1, algo="iqn", pb_file=str(TMP / "pb.txt"),
                             mid_start_every_s=1.0))
    rd = cfgmod.run_dir(cfg)
    rd.mkdir(parents=True, exist_ok=True)
    T.prepare_guide(cfg, rd)
    for champ in (False, True):
        if champ:                                       # coasts now and then: slower than the PB everywhere
            T.write_json(rd / "best.json", {"champion_ms": 20000})
            T.write_json(rd / "champion_actions.json", {"ms": 20000, "ticks": 5,
                                                        "acts": [[0, 1 if i % 8 == 0 else 0] for i in range(330)]})
        env = T.TMEnv(cfg, rd)
        env.g.info.max_snapshots_per_session = 14       # room for 12: 6 from each lap
        env.reset(seed=0)
        ai = [s for s in env.starts if "n" in s]
        pb = [s for s in env.starts if "n" not in s]
        zs = [[float(s["pos"][2]) for s in x] for x in (ai, pb)]
        if champ:
            check("IQN: start points from the champion AND the PB", 3 <= len(ai) <= 6 and 3 <= len(pb) <= 6, zs)
            check("the champion's reach the last part", max(zs[0]) > 600, zs)
            check("the PB's reach the last part", max(zs[1]) > 600, zs)
        else:
            check("IQN without a champion: PB only", not ai and len(pb) >= 6, zs)
        env.close()

    # a start point keeps the PB's last steer + gas/brake: the shake holds them (a slide stays a slide), the AI sees them
    (TMP / "pb.txt").write_text("0 accel 1\n3000 steer -100\n3000 brake 1\n5000 steer 40\n5000 accel 0\n6500 brake 0\n8000 accel 1\n")
    cfg = dict(cfg, run="held", _iqn_modes=4)
    rd = cfgmod.run_dir(cfg)
    rd.mkdir(parents=True, exist_ok=True)
    T.prepare_guide(cfg, rd)
    env = T.TMEnv(cfg, rd)
    env.reset(seed=0)
    want = [(1000, 0.0, 0), (4100, -100 / 127, 3), (5800, 40 / 127, 2), (7300, 40 / 127, 1)]
    got = {}
    for st in env.starts:
        env.g.restore(st["snap"])
        got[env.g.next_tick * 10] = (st["pa"][0], [m for m in range(4) if list(T.MODE_VEC[m]) == list(st["pa"][1:4])][0])
    near = [got[min(got, key=lambda x: abs(x - ms))] for ms, _, _ in want]
    check("start points know the PB's last steer and gas / brake", all(abs(a[0] - s) < 1e-6 and a[1] == m for a, (_, s, m) in zip(near, want)), near)
    env.close()

    # practice where the PB gains speed on the champion: same pace up to 300 m, the PB jumps 40 -> 80 m/s there
    cfg = dict(cfg, run="gain", mid_start_every_s=2.0)
    rd = cfgmod.run_dir(cfg)
    rd.mkdir(parents=True, exist_ok=True)
    (TMP / "pb.txt").write_text("0 accel 1\n")
    T.prepare_guide(cfg, rd)
    env = T.TMEnv(cfg, rd)
    env.g.info.max_snapshots_per_session = 64
    env.reset(seed=0)
    pts = env.starts
    fine = [s for s in pts if s["fine"]]
    check("a short PB gets start points between the 2 s ones", len(fine) > 1.5 * (len(pts) - len(fine)) > 0, (len(fine), len(pts)))
    check("no champion: no such picks", env._gain_starts() is None)
    z = np.arange(0.0, 1001.0, 5.0)
    env.cprof = (z, 2.5 * z)
    env.pbprof = (z, np.where(z < 300, 2.5 * z, 750 + 1.25 * (z - 300)))
    w, at = env._gain_starts(), np.array([s["s"] for s in pts])
    check("picks go to the last 100 m before the gain + one point after it", w[(at > 150) & (at < 340)].sum() > 0.999 and w[at > 300].sum() > 0.05, list(zip(at, w)))
    got = [(at[env._pick_start()], env.gained, env.no_slide) for _ in range(400)]
    check("half of the picks", 0.4 < np.mean([g for _, g, _ in got]) < 0.6 and all(150 < a < 340 for a, g, _ in got if g))
    check("only those go without a slide try", all(g == n for _, g, n in got))
    env.cur = {"cp": T.Curriculum.BIG, "s": None}
    check("the curriculum keeps its 2 s steps", not pts[env._cur_pick()]["fine"])
    env.close()

    import iqn
    iqn.NM[0], obs = 4, np.array([0.6] + [0.0] * 9 + [1.0] * 4)
    sl, acts = iqn.Slides(1, np.random.default_rng(0), 1.0), []
    for skip in (True, False):
        sl.end(0, skip)
        acts.append(sl.act(0, obs, 40, 84))
    check("no slide try on such a lap", acts[0] is None and acts[1] is not None, acts)

    print("ALL PASSED" if not FAILS else f"FAILED: {FAILS}")
    shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
