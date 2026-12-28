"""The three learner switches of 2026-12-28: iqn_opt_eps, iqn_clear, iqn_batch.
Usage: python tests/test_upgrades.py   (~1 min, fake tickgym; PASS / FAIL lines, exit 1 on failure)"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]
import numpy as np  # noqa: E402
import torch  # noqa: E402

import config as cfgmod  # noqa: E402
import iqn  # noqa: E402

torch.set_num_threads(1)
FAILS = []
SPEC = {"arch": "mlp", "hid": 32, "head": "factored", "modes": 4}


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f" ({extra})" if extra != "" and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def settings():
    c = cfgmod.coerce
    d = c({})
    check("defaults and limits", (d["iqn_batch"], type(d["iqn_batch"])) == (512, int) and c({"iqn_batch": "256"})["iqn_batch"] == 256
          and c({"iqn_batch": 7})["iqn_batch"] == 128 and c({"iqn_clear": 5})["iqn_clear"] == 0.95 and c({"iqn_clear": -1})["iqn_clear"] == 0
          and c({"iqn_opt_eps": "4e-6"})["iqn_opt_eps"] == 4e-6 and c({"iqn_opt_eps": 0})["iqn_opt_eps"] == 1e-8)


def clear():
    """gap = value of the driven action minus the best one, also when bends are seen from one side, without changing the rest."""
    torch.manual_seed(0)
    canon = (np.array([1, 0, 2, 3, 4, 5]), np.array([-1, -1, 1, 1, 1, 1], np.float32), [0, 1])
    for net in (iqn.make_net(SPEC, 6, 84), iqn.IQNNet(6, 84, 32, "factored", 4, canon=canon)):
        torch.nn.init.normal_(net.adv[2].weight, std=0.1)
        x, taus, ac = torch.randn(64, 6), torch.rand(64, 8), torch.arange(64)
        with torch.no_grad():
            q = net(x, taus).mean(1)
            ac[0] = q[0].argmax()
            z, gap = net.taken(x, taus, ac, gap=True)
            want = q.gather(1, ac[:, None]) - q.amax(1, keepdim=True)
        check("the gap to the best action", gap.shape == (64, 1) and float(gap[0]) == 0 and torch.allclose(gap, want, atol=1e-5)
              and torch.equal(z, net.taken(x, taus, ac)) and float(gap.min()) < -0.01, (gap[:4], want[:4]))


def replay(n=4000, dim=5):
    rng = np.random.default_rng(0)
    buf = iqn.Replay(n, dim)
    for _ in range(n):                                                                 # one state, action 0 pays 0.01 more
        a = int(rng.integers(0, 84))
        buf.add(np.ones(dim, np.float32), a, [0.01 * (a == 0)], 1, np.ones(dim, np.float32), 1, 0.0)
    return buf


def learn(steps, **kw):
    torch.manual_seed(1)
    np.random.seed(1)
    iqn.set_batch(kw)
    net, tgt = iqn.make_net(SPEC, 6, 84), iqn.make_net(SPEC, 6, 84)
    for p in (*net.adv_s.parameters(), *net.adv_m.parameters()):                       # no wrong favourite to unlearn first
        torch.nn.init.zeros_(p)
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.RAdam(net.parameters(), lr=1e-3, eps=2e-7)
    st = {"ctr": np.zeros(8, np.int64), "cum": None, "acc": torch.zeros(2), "n": 0, "busy": 0.0, "wp": 0.0, "sl": torch.tensor([0.01, 0.01]),
          "pars": (list(tgt.parameters()), list(net.parameters())), "learner": "linesight"}
    cfg = dict(cfgmod.DEFAULTS, _iqn_horizon="minirace", **kw)
    for _ in range(steps):
        iqn.learn_step(net, tgt, opt, BUF, threading.Lock(), cfg, 0, 100, False, False, "minirace", True, st, "cpu")
    iqn.set_batch({})
    q = net(torch.cat([torch.ones(1, 5), torch.full((1, 1), 0.5)], 1), iqn.grid_taus(8, 0.0, "cpu")).mean(1)[0]
    return st["ctr"], float((q[0] - q[1:].mean()).detach())


def optimizer():
    """The saved optimizer state brings its old eps along: it must not win over the setting."""
    p = [torch.nn.Parameter(torch.ones(2))]
    old, new = torch.optim.RAdam(p, lr=1e-3, eps=1e-4), torch.optim.RAdam(p, lr=1e-3, eps=4e-6)
    p[0].grad = torch.ones(2)
    old.step()
    iqn.load_opt(new, old.state_dict())
    check("a loaded optimizer keeps the brake of this start", new.param_groups[0]["eps"] == 4e-6 and float(new.state[p[0]]["step"]) == 1)


def training(tmp):
    """A run from before resumes with all three on: same network at the start, the settings arrive in the learner."""
    for f in REPO.glob("*.py"):
        shutil.copy(f, tmp)
    rd = tmp / "runs" / "A"
    env = dict(os.environ, PYTHONPATH=str(REPO / "tests"), TMAI_IQN_WARMUP="3000", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")

    def run(until, **kw):
        (tmp / "config.json").write_text(json.dumps(dict({"algo": "iqn", "map": "fake:1000:asphalt", "run": "A", "envs": 2, "iqn_search_cars": 0,
                                                          "test_every_laps": 9999, "time_limit_min": 3, "iqn_resume_fill": 0}, **kw)))
        out, ev = tmp / "out.txt", rd / "events.jsonl"
        n0 = len(ev.read_text().splitlines()) if ev.exists() else 0
        with open(out, "w") as fh:
            p = subprocess.Popen([sys.executable, "tm_ai.py", "train"], cwd=tmp, env=env, stdout=fh, stderr=fh)
        try:
            t0 = time.time()
            while p.poll() is None and time.time() - t0 < 100:
                up = [e for e in map(json.loads, (ev.read_text().splitlines() if ev.exists() else [])[n0:]) if e["k"] == "upd"]
                if len(up) >= until:
                    break
                time.sleep(0.2)
            (rd / "STOP").write_text("stop")
            p.wait(60)
        finally:
            p.kill()
        s = out.read_text(encoding="utf-8", errors="replace")
        check("  no error in the log", "Traceback" not in s and "!!!" not in s and p.returncode == 0, s[-1500:])
        return s, torch.load(rd / "latest.pt", map_location="cpu")

    s, d = run(1)
    check("new run: as before", "optimizer brake 0.0001, clearer choices off, 512 samples" in s and d["opt"]["param_groups"][0]["eps"] == 1e-4, s[-1500:])
    s, d2 = run(2, iqn_opt_eps=4e-6, iqn_clear=0.9, iqn_batch=256)
    check("resumed with all three", f"Resumed IQN from latest.pt ({d['steps']:,} steps)" in s and "optimizer brake 4e-06, clearer choices x0.9, 256 samples" in s
          and d2["opt"]["param_groups"][0]["eps"] == 4e-6 and d2["steps"] > d["steps"]
          and d2["opt"]["state"][0]["step"] > d["opt"]["state"][0]["step"], s[-1500:])


settings()
clear()
BUF = replay()
c1, c2 = (learn(4, iqn_batch=n)[0] for n in (512, 256))
check("half the batch: half the samples per update", (int(c1[1]), int(c2[1]), int(c1[2]), int(c2[2])) == (2048, 1024, 4, 4), (c1, c2))
g0, g9 = learn(500, iqn_batch=64)[1], learn(500, iqn_batch=64, iqn_clear=0.9)[1]
check("clearer choices: the gap grows well beyond the plain one", 0.005 < g0 < 0.02 and g9 > 2 * g0, (g0, g9))
optimizer()
with tempfile.TemporaryDirectory(prefix="tmai_upg_", ignore_cleanup_errors=True) as d:
    training(Path(d))
print("ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED")
sys.exit(bool(FAILS))
