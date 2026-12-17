"""Search branch save / restore (env.py BRANCH_STATE, TMEnv.branch_save / branch_restore, car_worker's branch /
restore / commit messages). Usage: python tests/test_branch.py (no game needed, ~20 s).
1a static: every attribute step / reset / _read_lidar / _obs (and the methods they call) or rewards.step_terms write
   is in BRANCH_STATE or BRANCH_IGNORE. 1b dynamic: same over whole fake laps (checkpoint, wall, a mid-start).
2  identity: save, drive A, restore, A again / B, restore, A again = identical (crossing a checkpoint; a lap end).
3  car_worker through a Pipe: the message table; CarPool.send / poll."""
import ast, json, os, pickle, shutil, sys, tempfile, threading, types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="tmai_branch_"))
for f in REPO.glob("*.py"):
    shutil.copy(f, TMP)
os.chdir(TMP)
os.environ["TICKGYM_FAKE_WALL"] = "150"          # read when the fake is imported
sys.path[:0] = [str(REPO / "tests"), str(TMP)]
(TMP / "config.json").write_text(json.dumps({"map": "x", "run": "t", "envs": 1}))

import numpy as np  # noqa: E402
import config as cfgmod  # noqa: E402
import tm_ai as T  # noqa: E402
import env as E  # noqa: E402

FAILS = []
LISTED = set(E.BRANCH_STATE) | set(E.BRANCH_IGNORE)


def check(ok, what):
    print(("PASS" if ok else "FAIL") + ": " + what)
    if not ok:
        FAILS.append(what)


# ---- 1a static guard ----------------------------------------------------------------------------------------
MUT = {"append", "extend", "update", "setdefault", "pop", "clear", "insert", "remove", "popleft", "appendleft"}


def _base(n, names):
    while isinstance(n, (ast.Subscript, ast.Attribute)):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in names:
            return n.attr
        n = n.value
    return None


def _scan(fn, names):
    out, calls = set(), set()
    for n in ast.walk(fn):
        tg = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, (ast.AugAssign, ast.AnnAssign)) else []
        for t in tg:
            for e in (t.elts if isinstance(t, ast.Tuple) else [t]):
                a = _base(e, names)
                if a:
                    out.add(a)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            if n.func.attr in MUT and _base(n.func.value, names):
                out.add(_base(n.func.value, names))
            if isinstance(n.func.value, ast.Name) and n.func.value.id in names | {"RW"}:
                calls.add(("RW." if n.func.value.id == "RW" else "") + n.func.attr)
    return out, calls


def static_guard():
    cls = next(n for n in ast.parse((TMP / "env.py").read_text()).body if isinstance(n, ast.ClassDef) and n.name == "TMEnv")
    meths = {f.name: f for f in cls.body if isinstance(f, ast.FunctionDef)}
    rfn = {f.name: f for f in ast.parse((TMP / "rewards.py").read_text()).body if isinstance(f, ast.FunctionDef)}
    seen, todo, attrs = set(), ["step", "reset", "_read_lidar", "_obs", "RW.step_terms"], set()
    while todo:
        m = todo.pop()
        if m in seen or m in ("branch_save", "branch_restore", "_branch_drop"):
            continue
        seen.add(m)
        fn = rfn.get(m[3:]) if m.startswith("RW.") else meths.get(m)
        if fn is None:
            continue
        a, c = _scan(fn, {"self", "env"})
        attrs |= a
        todo += [x if x.startswith("RW.") or x in meths else "RW." + x for x in c]
    missing = sorted(attrs - LISTED)
    check(not missing and len(seen) > 20, f"static guard: {len(attrs)} written attributes in {len(seen)} functions, "
                                          f"not listed: {missing}")


# ---- helpers --------------------------------------------------------------------------------------------------
def make_env(run, **kw):
    cfg = cfgmod.coerce(dict(cfgmod.DEFAULTS, map="x", run=run, envs=1, algo="ppo", **kw))
    return T.TMEnv(cfg, cfgmod.run_dir(cfg))


def ctl(env):
    """Gas, but at most 19 m/s before the wall at z=150 (faster wrecks the car)."""
    z, v = float(env._last_t.vehicle.position[2]), float(env._last_t.vehicle.speed)
    return np.array([0.0, 1.0 if (z < 152 and v > 18) else 0.0])


def snap(env):
    d = {}
    for k, v in env.__dict__.items():
        if k in ("g", "session", "_branch"):
            continue
        try:
            d[k] = pickle.dumps(v)
        except Exception:
            d[k] = repr(v)
    return d


def dynamic_guard():
    env = make_env("dyn", mid_start_p=1.0)
    env.reset()
    steps = []
    for _ in range(3000):                         # spawn lap with the controller -> champion_actions.json
        o, r, te, tr, info = env.step(ctl(env))
        if te or tr:
            break
    check(info.get("finished"), f"controller lap finishes ({info.get('end')}, {info.get('race_ms')} ms)")
    T.write_json(env.run_dir / "champion_actions.json", {"acts": [list(a) for a in env.acts], "ticks": env.ticks})
    T.write_json(env.run_dir / "best_run.json", {"ms": info["race_ms"]})
    changed, mids = set(), 0
    for lap in range(3):
        before = snap(env)
        env.reset()
        mids += env.start_i is not None
        for _ in range(3000):
            a = snap(env)
            o, r, te, tr, info = env.step(ctl(env) if lap < 2 else np.array([0.0, 0.0]))   # lap 3: hits the wall
            b = snap(env)
            changed |= {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
            if te or tr:
                break
        after = snap(env)
        changed |= {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    changed = {"np_random" if k == "_np_random" else k for k in changed} - {"_np_random_seed"}
    missing = sorted(changed - LISTED)
    check(mids > 0 and not missing, f"dynamic guard: {len(changed)} changed attributes over 3 laps "
                                    f"({mids} mid-starts), not listed: {missing}")
    env.close()


def drive(env, acts):
    out = []
    for a in acts:
        o, r, te, tr, info = env.step(np.asarray(a, dtype=np.float64))
        info = {k: v for k, v in info.items() if k != "tm"}
        out.append((o.copy(), r, te, tr, json.dumps(info, sort_keys=True, default=str)))
        if te or tr:
            break
    return out


def same(x, y):
    return len(x) == len(y) and all(np.array_equal(a[0], b[0]) and a[1:] == b[1:] for a, b in zip(x, y))


def identity(pre, A, B, what):
    env = make_env("idn", mid_start_p=0.0)
    env.reset()
    while float(env._last_t.vehicle.position[2]) < pre:     # drive to z = pre
        env.step(ctl(env))
    env.trial = True
    o0 = env.branch_save().copy()
    fails0 = env.fails.copy()
    a1 = drive(env, A)
    o1 = env.branch_restore()
    a2 = drive(env, A)
    env.branch_restore()
    b = drive(env, B)
    env.branch_restore()
    a3 = drive(env, A)
    o4 = env.branch_restore()
    ends = [x[4] for x in a1 if x[2] or x[3]]
    check(same(a1, a2) and same(a1, a3) and not same(a1, b) and np.array_equal(o0, o1) and np.array_equal(o0, o4)
          and np.array_equal(fails0, env.fails), f"identity {what}: {len(a1)} steps, ends {[json.loads(e)['end'] for e in ends]}, "
                                                 f"cp {json.loads(a1[0][4])['cp']} -> {json.loads(a1[-1][4])['cp']}")
    env.close()
    return a1


# ---- 3 car_worker through a Pipe ------------------------------------------------------------------------------
def worker():
    import multiprocessing as mp
    cfg = cfgmod.coerce(dict(cfgmod.DEFAULTS, map="x", run="cw", envs=1, algo="ppo", mid_start_p=0.0))
    a, b = mp.Pipe()
    th = threading.Thread(target=T.car_worker, args=(cfg, str(cfgmod.run_dir(cfg)), b), daemon=True)
    th.start()
    ready = a.recv()
    gas, coast = np.array([0.0, 0.0]), np.array([0.0, 1.0])
    a.send({"spawn": True})
    check(not a.poll(0.5), "{'spawn'}: no reply")
    for _ in range(5):
        a.send(gas)
        m = a.recv()
    check(m[0] == "step" and len(m) == 6, "action: step reply")
    a.send({"branch": True})
    br = a.recv()
    check(br[0] == "step" and br[2] == 0.0 and br[3] is False and br[4] == {"restored": True} and np.array_equal(br[1], m[1]),
          "{'branch'}: reply with the current obs")
    for _ in range(400):                                   # full gas into the wall: the lap ends, no reset in trial
        a.send(gas)
        m = a.recv()
        if m[3]:
            break
    end_obs = m[1]
    check(m[3] and "terminal_observation" in m[4] and np.array_equal(m[4]["terminal_observation"], end_obs)
          and "TimeLimit.truncated" in m[4], f"lap end in trial: terminal obs set ({m[4].get('end')})")
    a.send({"restore": True})
    rs = a.recv()
    check(rs[4] == {"restored": True} and np.array_equal(rs[1], br[1]), "{'restore'}: obs at the branch (no reset)")
    a.send(coast)
    s1 = a.recv()
    a.send({"restore": True})
    a.recv()
    a.send({"commit": coast})
    c1 = a.recv()
    check(c1[0] == "step" and np.array_equal(c1[1], s1[1]) and c1[2] == s1[2], "{'commit': a}: steps a like an action")
    for _ in range(400):                                   # trial off: a lap end resets the car again
        a.send(gas)
        m = a.recv()
        if m[3]:
            break
    check(m[3] and np.array_equal(m[1], ready[1]), "after commit: a lap end resets (spawn obs)")
    import tickgym                                         # TICK hiccup during a restore: new lap, "car restarted"
    a.send({"branch": True})
    a.recv()
    orig = T.TMEnv.branch_restore
    T.TMEnv.branch_restore = lambda self: (_ for _ in ()).throw(tickgym.TransportError("test"))
    try:
        a.send({"restore": True})
        m = a.recv()
    finally:
        T.TMEnv.branch_restore = orig
    check(m[3] and m[4].get("end") == "car restarted" and np.array_equal(m[1], ready[1]),
          "restore fails: lap reset, reply 'car restarted'")
    a.send(gas)
    m = a.recv()
    check(m[0] == "step" and not m[4].get("restored"), "after a failed restore: trial off, steps as usual")
    a.send(None)
    th.join(5)
    # CarPool.send passes dicts through; poll keeps restored replies out of the step profile
    sent = []
    ns = types.SimpleNamespace(sent=[None], cov=None, cov_sent=[-1], conns=[types.SimpleNamespace(send=sent.append)])
    T.CarPool.send(ns, 0, {"commit": gas})
    check(sent and isinstance(sent[0], dict) and ns.sent[0] is not None, "CarPool.send: dict as it is, sent[i] set")
    x, y = mp.Pipe()
    y.send(("step", br[1], 0.0, False, {"restored": True}, (1.0, 0, 0, 0)))
    y.send(("step", br[1], 0.0, False, {}, (1.0, 0, 0, 0)))
    from multiprocessing.connection import wait
    ns = types.SimpleNamespace(_wait=wait, conns=[x], idx={id(x): 0}, sent=[1.0], cov=None, prof=np.zeros(5))
    got = []
    while len(got) < 2:
        got += T.CarPool.poll(ns, 1.0)
    check(ns.prof[4] == 1 and ns.prof[0] == 1.0, f"CarPool.poll: restore replies not counted as steps ({ns.prof[4]:.0f})")


if __name__ == "__main__":
    static_guard()
    dynamic_guard()
    gas, coast, left = [0.0, 0.0], [0.0, 1.0], [-0.5, 0.0]
    a1 = identity(470, [gas] * 30, [coast] * 30, "crossing a checkpoint")
    check(json.loads(a1[0][4])["cp"] < json.loads(a1[-1][4])["cp"], "A crosses a checkpoint")
    a1 = identity(100, [gas] * 200, [coast] * 5 + [gas] * 30, "lap end (wall)")
    check(a1[-1][2] or a1[-1][3], "A ends the lap")
    worker()
    shutil.rmtree(TMP, ignore_errors=True)
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)
