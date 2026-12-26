"""Backward curriculum (env.Curriculum + TMEnv._cur_pick, IQN): when laps from the spawn can't get past a checkpoint,
a share of the would-be spawn laps start at the last start point before it, moving back as they get through.
1. Curriculum logic on made-up laps: wall found, waits WAIT_S, moves back at 50 %, forward when far too hard, off
   once spawn laps finish; a resume keeps the saved spot.
2. TMEnv._cur_pick picks the last start point before the wall checkpoint and not past the spot; None = spawn. Real
   (fake-game) start points: one step back = the previous point, a lost snapshot doesn't count. Pace laps get no slide try
   (iqn.Slides), wall laps do: what the car process tells about its first lap and the lap after a lap end.
3. A fresh 1-min fake IQN run with a wall at z=150 (TICKGYM_FAKE_WALL, wrecks faster than 20 m/s) and a PB that
   brakes for it: curriculum.json names checkpoint 1 and curriculum laps start before CP1 (z 500).
Usage: python tests/test_curriculum.py   (about 1.5 minutes)"""
import json, multiprocessing, os, shutil, subprocess, sys, tempfile, threading
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="tmai_curric_"))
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


def logic():
    rd = TMP / "runs" / "logic"
    rd.mkdir(parents=True)
    T.say = lambda *a, **k: None
    cu = T.Curriculum(rd, {"algo": "iqn", "curriculum_p": 0.3})
    ev = []
    log = lambda **k: ev.append(k)
    for n in range(100):                                    # 95 % of spawn laps end before CP1
        cu.add({"cp": 0, "finished": n % 20 == 0, "cp0": 0, "end": "stuck" if n % 20 else "finished"})
    check("wall = checkpoint 1", cu.wall() == 1, cu.wall())
    cu.update(log, now=1000.0)
    check("no curriculum before the wall held WAIT_S", cu.cp is None)
    cu.update(log, now=1000.0 + cu.WAIT_S)
    d = T.read_json(rd / "curriculum.json")
    check("curriculum.json: cp 1, s None", d.get("cp") == 1 and d.get("s") is None, d)
    for n in range(cu.N):                                   # 12/20 laps from 420 m get past CP1
        cu.add({"cur": 1, "cur_cp": 1, "mid": True, "cur_s": 420.0, "cp": 1 if n < 12 else 0, "end": "stuck"})
    cu.update(log, now=2000.0)
    check("moved back after 60 % got through", cu.s == 419.0 and cu.back == [None], (cu.s, cu.back))
    for n in range(3 * cu.N):                               # from the earlier point: none get through
        cu.add({"cur": 1, "cur_cp": 1, "mid": True, "cur_s": 380.0, "cp": 0, "end": "stuck"})
    cu.update(log, now=2001.0)
    check("one point forward again when < 10 % get through", cu.s is None and cu.back == [], (cu.s, cu.back))
    T.write_json(rd / "curriculum.json", {"cp": 1, "s": 212.0, "back": [None, 300.0]})
    re = T.Curriculum(rd, {"algo": "iqn"})                  # a resume: nothing driven yet
    re.update(log, now=2002.0)
    check("resume keeps the wall and the spot", (re.cp, re.s, re.back) == (1, 212.0, [None, 300.0]), (re.cp, re.s, re.back))
    re.s = -1.0
    for n in range(re.N):                                   # already at the spawn: nothing further back
        re.add({"cur": 1, "cur_cp": 1, "cur_s": 0.0, "cp": 1, "end": "stuck"})
    re.update(log, now=2003.0)
    check("no move back behind the spawn", re.back == [None, 300.0], re.back)
    re.s, re.res = None, []
    for n in range(re.N):                                   # cars with different start points: 202 m and 54 m
        re.add({"cur": 1, "cur_cp": 1, "cur_s": 54.0 if n % 4 == 0 else 202.0, "cp": 1, "end": "stuck"})
    re.update(log, now=2004.0)
    check("mixed start points: one far one doesn't pull it back", re.s == 201.0, re.s)
    re.s, re.res = None, []
    for n in range(re.N):                                   # new start points at every map change, too far back = not through
        x = 1394.0 - 4 * n
        re.add({"cur": 1, "cur_cp": 1, "cur_s": x, "cp": 1 if x >= 1350 else 0, "end": "stuck"})
    re.update(log, now=2005.0)
    check("steps back to the middle of the starts that got through", re.s == 1371.0, re.s)
    cu.add({"cur": 1, "cur_cp": 2, "mid": True, "cur_s": 380.0, "cp": 0, "end": "stuck"})
    check("laps for another wall are ignored", cu.res == [])
    for n in range(200):                                    # now 50 % of spawn laps finish
        cu.add({"cp": 2, "finished": n % 2 == 0, "cp0": 0, "end": "finished"})
    cu.update(log, now=3000.0)
    cu.update(log, now=3000.0 + cu.WAIT_S)
    check("off once spawn laps finish", cu.cp is None and T.read_json(rd / "curriculum.json").get("cp") is None)
    check("events logged", [e["what"] for e in ev] == ["wall", "back", "forward", "back", "back", "wall"], ev)
    # pace practice: enough laps finish + a PB file -> from the PB's states near the finish, back by pace
    pc = T.Curriculum(rd, {"algo": "iqn", "pb_file": "pb.txt", "pb_seconds": 40.0})
    spawn = lambda f: [pc.add({"cp": 2, "finished": f, "cp0": 0, "race_ms": 45000, "end": "finished"}) for _ in range(200)]
    hold = lambda t: (pc.update(log, now=t), pc.update(log, now=t + pc.WAIT_S))
    lap = lambda s, ms: pc.add({"cur": 1, "cur_cp": pc.BIG, "mid": True, "cp0": 2, "cur_s": s, "cp": 2, "finished": True,
                                "race_ms": ms, "end": "finished"})
    spawn(True)
    hold(5000.0)
    check("pace practice starts before the finish", pc.cp == pc.BIG and pc.s is None, (pc.cp, pc.s))
    [lap(900.0, 42000) for _ in range(pc.N)]
    pc.update(log, now=6000.0)
    check("slow finishes don't move it back", pc.s is None, pc.s)
    [lap(900.0, 40300) for _ in range(pc.N)]
    pc.update(log, now=6001.0)
    check("PB pace moves it back", pc.s == 899.0, pc.s)
    spawn(False)
    hold(7000.0)
    check("a wall takes over", pc.cp == 3, pc.cp)
    spawn(True)
    pc = T.Curriculum(rd, {"algo": "iqn", "pb_file": "pb.txt", "pb_seconds": 40.0})     # resume in between
    spawn(True)
    hold(8000.0)
    check("pace practice comes back at its spot", (pc.cp, pc.s, pc.back) == (pc.BIG, 899.0, [None]), (pc.cp, pc.s, pc.back))
    off = T.Curriculum(rd, {"algo": "iqn", "curriculum_p": 0.0})
    check("curriculum_p 0 deletes curriculum.json", not off.on and not (rd / "curriculum.json").exists())
    check("PPO never runs it", not T.Curriculum(rd, {"algo": "ppo"}).on)


def pick():
    cfg = cfgmod.coerce(dict(cfgmod.DEFAULTS, map="x", run="pick", envs=1, algo="iqn"))
    rd = cfgmod.run_dir(cfg)
    rd.mkdir(parents=True, exist_ok=True)
    env = T.TMEnv(cfg, rd)
    env.starts = [{"s": 100.0, "taken": 0}, {"s": 300.0, "taken": 0}, {"s": 450.0, "taken": 0},
                  {"s": 600.0, "taken": 1}, {"s": 800.0, "taken": 1}]
    env._starts_line = env._line_m
    env.cur = {"cp": 1, "s": None}
    check("spot None: last start before CP1", env._cur_pick() == 2, env._cur_pick())
    env.cur = {"cp": 1, "s": 449.0}
    check("spot 449 m: the one before", env._cur_pick() == 1, env._cur_pick())
    env.cur = {"cp": 1, "s": 99.0}
    check("spot behind every start point: spawn (None)", env._cur_pick() is None)
    env.cur = {"cp": 2, "s": None}
    check("wall CP2: last start before CP2", env._cur_pick() == 4)
    check("curriculum_p read for IQN training cars", env.cur_p == 0.3, env.cur_p)
    env.close()
    (TMP / "pb.txt").write_text("0 accel 1\n")
    cfg.update(run="real", pb_file=str(TMP / "pb.txt"), iqn_mid_start_p=0.0, curriculum_p=0.9)
    rd = cfgmod.run_dir(cfg)
    T.prepare_guide(cfg, rd)
    T.write_json(rd / "curriculum.json", {"cp": 1, "s": None, "back": []})
    env = T.TMEnv(cfg, rd)
    act = np.array([10, 0])

    def lap():                                              # reset until a curriculum lap, one step -> its cur_s
        for _ in range(50):
            env.reset()
            if env.cur_lap is not None:
                break
        return env.step(act)[4].get("cur_s")
    env.reset()                                             # reads curriculum.json
    a = [lap() for _ in range(10)]
    pts = sorted(st["s"] for st in env.starts if st["taken"] < 1 and not st.get("fine"))
    check("works with practice starts off (iqn_mid_start_p 0)", len(pts) > 1 and set(a) == {pts[-1]}, (a, pts))
    env.cur["s"] = min(a) - 1.0
    check("one point back = the previous start point", lap() == pts[-2], pts)
    env.starts.append(dict(env.starts[-1], pb=False, s=990.0))        # a champion start point nearer to the finish
    env._starts_line, env.cur = env._line_m, {"cp": T.Curriculum.BIG, "s": None}
    i = env._cur_pick()
    check("pace practice: only the PB's own states", env.starts[i].get("pb") and env.starts[i]["s"] < 990.0)
    env.starts.pop()
    env.cur = {"cp": 1, "s": None}
    G, restore = type(env.g), type(env.g).restore

    def lost(s, snap):
        raise T.TransportError("lost")
    G.restore = lost
    for _ in range(20):
        env.reset()
        if not env.starts:
            break
    G.restore = restore
    check("a lost start point is not a curriculum lap", not env.starts and "cur" not in env.step(act)[4])
    env.close()

    def car(cp):                                            # -> no slide try on lap 1, on lap 2; how lap 1 is logged
        T.write_json(rd / "curriculum.json", {"cp": cp, "s": None, "back": []})
        me, its = multiprocessing.Pipe()
        th = threading.Thread(target=T.car_worker, daemon=True,      # p > 0: start points before lap 1
                              args=(dict(cfg, iqn_mid_start_p=1e-9, curriculum_p=1.0), rd, its))
        th.start()
        first, done = me.recv()[6], False
        while not done:
            me.send(act)
            done, info = me.recv()[3:5]
        me.send(None)
        th.join()
        return first, info["no_slide"], info.get("cur"), info.get("gain")
    a = car(T.Curriculum.BIG)
    check("pace laps: no slide try, not logged as gain laps", a == (True, True, 1, None), a)
    a = car(1)
    check("wall laps keep the slide tries", a == (False, False, 1, None), a)


def e2e():
    d = Path(tempfile.mkdtemp(prefix="tmai_curric_run_"))
    for f in REPO.glob("*.py"):
        shutil.copy(f, d)
    (d / "pb.txt").write_text("0 accel 1\n2500 accel 0\n2500 brake 1\n3500 brake 0\n3500 accel 1\n")
    (d / "config.json").write_text(json.dumps({"map": "x", "run": "t", "envs": 2, "test_every_laps": 3,
                                               "time_limit_min": 3, "algo": "iqn", "pb_file": "pb.txt",
                                               "curriculum_p": 0.5}))
    env = dict(os.environ, PYTHONPATH=str(REPO / "tests"), TMAI_IQN_WARMUP="3000", TICKGYM_FAKE_WALL="150",
               TMAI_CUR_WAIT_S="0")
    subprocess.run([sys.executable, "-u", "tm_ai.py", "train", "--new"], cwd=d, env=env, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=500)
    rd = d / "runs" / "t"
    ev = [json.loads(l) for l in open(rd / "events.jsonl")]
    laps = [e for e in ev if e["k"] == "lap"]
    cur = [e for e in laps if e.get("cur")]
    walls = [e for e in ev if e["k"] == "curriculum"]
    cj = T.read_json(rd / "curriculum.json")
    log = (rd / "train.log").read_text(errors="replace") if (rd / "train.log").exists() else ""
    shutil.rmtree(d, ignore_errors=True)
    check("fake run: wall at checkpoint 1", any(w.get("cp") == 1 for w in walls), (walls, cj))
    check("fake run: curriculum laps logged", len(cur) > 0, f"{len(laps)} laps")
    check("fake run: curriculum laps start before CP1 (z 500)", all(0 <= (e.get("s0") or 0) <= 500 for e in cur),
          sorted({e.get("s0") for e in cur})[:10])
    check("fake run: no curriculum error", "Curriculum error" not in log)
    print(f"  {len(laps)} laps, {len(cur)} curriculum laps, events {walls[:4]}")


if __name__ == "__main__":
    logic()
    pick()
    e2e()
    print("ALL PASSED" if not FAILS else f"FAILED: {FAILS}")
    shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(1 if FAILS else 0)
