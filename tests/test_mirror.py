"""Mirrored maps (env.mirror_inputs, iqn_mirror): the inputs of a random moment in a mirrored world = the mirrored inputs.
Usage: python tests/test_mirror.py"""
import json, os, shutil, sys, tempfile
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="tmai_mirror_"))
for f in REPO.glob("*.py"):
    shutil.copy(f, TMP)
os.chdir(TMP)
sys.path[:0] = [str(REPO / "tests"), str(TMP)]
(TMP / "config.json").write_text(json.dumps({"map": "x", "run": "t", "envs": 1}))

import numpy as np  # noqa: E402
import config as cfgmod  # noqa: E402
import iqn  # noqa: E402
import tm_ai as T  # noqa: E402

cfg = cfgmod.coerce(dict(cfgmod.DEFAULTS, map="x", run="t", envs=1, algo="iqn", surf_more=True, grip_inputs=True, recall=True))
cfg = iqn.layout_cfg(cfg, cfgmod.run_dir(cfg), quiet=True)
env = T.TMEnv(cfg, cfgmod.run_dir(cfg))
env.reset()
rng = np.random.default_rng(0)
W = [1, 0, 3, 2]                                                   # fl <-> fr, rl <-> rr
RAY = [31 - i for i in range(32)] + [32, 33, 34, 35, 36, 37, 39, 38, 40]
FX = np.array([-1.0, 1.0, 1.0])
WH = ("fl", "fr", "rl", "rr")


def world():
    """A random moment: telemetry, line, lidar and the car's memory of the last steps."""
    q = rng.normal(size=4)
    return {"q": q / np.linalg.norm(q), "lv": rng.normal(size=3) * 20, "av": rng.normal(size=3), "p": rng.normal(size=3) * 9,
            "con": rng.integers(0, 2, 4), "slip": rng.integers(0, 2, 4), "spin": rng.normal(size=4) * 100,
            "mat": rng.integers(1, 40, 4), "gp": rng.integers(0, 5, 4), "ice": rng.random((2, 4)), "steer": int(rng.integers(-127, 128)),
            "hit": rng.integers(0, 2, 41).astype(bool), "dist": rng.random(41) * 100, "rmat": rng.integers(1, 40, 41),
            "line": np.cumsum(rng.normal(size=(60, 3)) * 4 + [0, 0, 5], 0), "prev": rng.normal(size=3) * 20,
            "mem": rng.normal(size=(5, 3)), "pa": rng.normal(size=8), "old": rng.normal(size=12), "rec": rng.normal(size=(41, 4))}


def mirrored(w):
    m = dict(w, q=w["q"] * [1, -1, -1, 1], lv=w["lv"] * FX, av=w["av"] * -FX, p=w["p"] * FX, line=w["line"] * FX, steer=-w["steer"],
             prev=w["prev"] * FX, ice=w["ice"][:, W], mem=w["mem"] * [-1, -1, 1], rec=w["rec"] * [-1, -1, -1, 1],
             pa=w["pa"] * np.tile([-1, 1, 1, 1], 2), old=w["old"] * np.tile([-1, 1, 1, 1], 3))
    m.update({k: w[k][W] for k in ("con", "slip", "spin", "mat", "gp")}, **{k: w[k][RAY] for k in ("hit", "dist", "rmat")})
    return m


def obs(w):
    rt = dict(wall_hit_this_step=0, wetness=0.3, slip_excess_ratio=0.7, brake_malus_start_tick_age=50.0, front_wheels_icing_grip_scale=0.5)
    rt.update({f"{k}_surface_gameplay_id": float(g) for k, g in zip(WH, w["gp"])})
    rt.update({f"{k}_icing_{n}": float(x) for n, row in zip(("state", "blend"), w["ice"]) for k, x in zip(WH, row)})
    t = NS(vehicle=NS(speed=float(np.linalg.norm(w["lv"])), linear_velocity=w["lv"], angular_velocity=w["av"], rotation=w["q"],
                      position=w["p"], in_water=0),
           wheels=NS(contact=w["con"], slipping=w["slip"], angular_velocity=w["spin"], material_id=w["mat"]),
           drivetrain=NS(steer=w["steer"], gear=3), runtime=NS(**rt), effects=NS(turbo=1, reactor_direction=1))
    env.dense = (w["line"], None, np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(w["line"], axis=0), axis=1))])
    env._lid, env._lid_mat, env._prev_lv = (w["hit"], w["dist"]), w["rmat"], w["prev"]
    env.mem, env.pa, env.pa_old = [list(r) for r in w["mem"]], w["pa"], w["old"]
    env._rdq = deque([list(r) for r in w["rec"]], maxlen=41)
    env.since_hit = env.air = 3
    return np.asarray(env._obs(t, 20.0), np.float32)


perm, sign = T.mirror_inputs(True, True, True)
seen = np.zeros(len(perm), bool)
for _ in range(60):
    w = world()
    a, b = obs(w), obs(mirrored(w))
    assert a.shape == perm.shape, (a.shape, perm.shape)
    bad = np.flatnonzero(np.abs(a[perm] * sign - b) > 1e-4)
    assert not len(bad), (bad[:20], (a[perm] * sign)[bad[:5]], b[bad[:5]])
    seen |= a != b
assert (np.sort(perm) == np.arange(len(perm))).all() and (perm[perm] == np.arange(len(perm))).all()
moved = (perm != np.arange(len(perm))) | (sign < 0)
print("PASS mirrored world = mirrored inputs;", int(moved.sum()), "of", len(perm), "inputs change,", int((moved & seen).sum()), "of them seen changing")
assert (moved & seen).sum() > 250
env.close()

# learning: only "full left + brake" (action 2) is ever good; with mirroring the network also learns "full right + brake"
import threading  # noqa: E402
import torch  # noqa: E402

torch.manual_seed(0), np.random.seed(0)
nm, lv, dim, H = 4, 5, len(perm), 140
buf = iqn.Replay(2048, dim)
buf.o[:] = buf.o2[:] = np.random.randn(2048, dim) * 0.3
buf.a[:] = np.random.randint(0, lv * nm, 2048)
buf.r[:, 0], buf.k[:], buf.end[:], buf.n = buf.a == 2, 1, 1, 2048
net, tgt = (iqn.make_net({"arch": "mlp", "hid": 64, "head": "factored", "modes": nm}, dim + 1, lv * nm) for _ in range(2))
st = {"ctr": np.zeros(4, np.int64), "cum": None, "acc": torch.zeros(2), "n": 0, "busy": 0.0, "scaler": None,
      "pars": (list(tgt.parameters()), list(net.parameters())),
      "mirror": (torch.from_numpy(np.append(perm, dim)), torch.from_numpy(np.append(sign, 1).astype(np.float32)), lv * nm, nm)}
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
iqn.lr_at = lambda *a: 1e-3
for _ in range(250):
    iqn.learn_step(net, tgt, opt, buf, threading.Lock(), {}, 0, H, False, False, "minirace", True, st, "cpu")
with torch.no_grad():
    q = net.q(torch.from_numpy(iqn.with_tau(buf.o[:200].astype(np.float32), 1.0)), grid=True).mean(0).numpy()
order = np.argsort(-q)
assert set(order[:2]) == {2, (lv - 1) * nm + 2} and q[order[1]] > 3 * abs(q[order[2]]), np.round(q, 2)
print("PASS learns the mirrored action too", np.round(q[order[:3]], 2))

# every bend from the same side (IQNNet canon): a moment and its mirror image get the same values, steering mirrored
import torch  # noqa: E402
spec = {"arch": "mlp", "hid": 32, "head": "factored", "modes": 4, "canon": [True, True, True]}
torch.manual_seed(0)
net = iqn.make_net(spec, len(perm) + 1, 41 * 4)
torch.nn.init.normal_(net.adv[2].weight, std=0.1)                  # (starts at 0)
x = torch.tensor(np.array([np.append(obs(world()), 0.5) for _ in range(40)]), dtype=torch.float32)
net.norm.update(net.norm_part(x))
mx = x[:, np.append(perm, len(perm))] * torch.tensor(np.append(sign, 1.0), dtype=torch.float32)
opp = torch.tensor([(40 - k // 4) * 4 + k % 4 for k in range(164)])                             # opposite level, same throttle
left = net.flipped(x)
assert 5 < int(left.sum()) < 35 and (net.flipped(mx) == ~left).all(), left
tau, ac = torch.rand(40, 8), torch.randint(0, 164, (40,))
z = net(x, tau)
assert z.std(2).min() > 1e-4 and torch.allclose(net(mx, tau), z[..., opp], atol=1e-5)
assert torch.allclose(net.taken(x, tau, ac), z[torch.arange(40), :, ac], atol=1e-4)
assert torch.allclose(net.taken(mx, tau, opp[ac]), net.taken(x, tau, ac), atol=1e-5)
p = net.prefer(x, tau)
assert torch.allclose(p - p.mean(1, keepdim=True), z.mean(1) - z.mean(1).mean(1, keepdim=True), atol=1e-4)
assert not any(k.startswith("c_") for k in net.state_dict())      # a run's files hold the same weights as before
base = cfgmod.coerce(dict(cfgmod.DEFAULTS, map="x", algo="iqn", run_type="base", base_name="b", map_pool=[{"map": "x"}]))
assert iqn.layout_cfg(base, cfgmod.run_dir(base), quiet=True)["_iqn_net"]["canon"] == [False, True, True]
assert "canon" not in iqn.layout_cfg(dict(base, iqn_mirror=False), cfgmod.run_dir(base), quiet=True)["_iqn_net"]
assert "canon" not in cfg["_iqn_net"]                             # a run on one map
print("PASS a bend and its mirror image: same values, mirrored steering; only new runs for every map")
