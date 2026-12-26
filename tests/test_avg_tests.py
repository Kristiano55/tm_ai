"""Every second champion test of a one-map IQN run drives an averaged network (iqn.AvgNet).
Usage: python tests/test_avg_tests.py   (~40 s, fake tickgym; PASS / FAIL lines, exit 1 on failure)"""
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]
import numpy as np  # noqa: E402
import torch  # noqa: E402

import config as cfgmod  # noqa: E402
import iqn  # noqa: E402

FAILS = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f" ({extra})" if extra and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def flat(net):
    out = np.empty(iqn.flat_size(net), np.float32)
    iqn.sd_to_flat(net.state_dict(), out)
    return out


def same(a, b):
    return a.keys() == b.keys() and all(a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]) for k in a)


def unit():
    make = lambda: iqn.make_net({"arch": "mlp", "hid": 512, "head": "factored", "modes": 4}, 10, 84)
    a, b, avg = make(), make(), iqn.AvgNet()
    b.norm.update(np.random.default_rng(0).normal(size=(64, 10)).astype(np.float32))
    avg.add(flat(a), 0)
    check("starts as the newest network", same(avg.sd(a), a.state_dict()) and avg.n == 0)
    for _ in range(2):
        avg.add(flat(b), 0)
    sd, sa, sb, pars = avg.sd(b), a.state_dict(), b.state_dict(), dict(b.named_parameters())
    w = 1 - 0.98 ** 2
    check("parameters: averaged", avg.n == 2 and all(torch.allclose(sd[k], sa[k] + w * (sb[k] - sa[k]), atol=1e-6) for k in pars)
          and not torch.equal(sd["body.0.weight"], sb["body.0.weight"]))
    check("input statistics: the newest", "norm.mean" in sd and all(torch.equal(sd[k], sb[k]) for k in sd if k not in pars)
          and not torch.equal(sb["norm.mean"], sa["norm.mean"]))
    avg.add(flat(a), 1)
    check("starts again after the learner swapped networks", same(avg.sd(a), sa) and avg.n == 0)


def train(tmp):
    """A short training: which tests drove the average?"""
    for f in REPO.glob("*.py"):
        shutil.copy(f, tmp)
    src = (tmp / "iqn.py").read_text(encoding="utf-8")
    (tmp / "iqn.py").write_text(src.replace("AVG_MIN = 50 ", "AVG_MIN = 2 "), encoding="utf-8")      # a few updates are enough here
    (tmp / "config.json").write_text(json.dumps({"map": "fake:400:asphalt", "run": "A", "algo": "iqn", "envs": 3, "test_every_laps": 2,
                                                 "iqn_net": "classic", "iqn_search_cars": 0, "time_limit_min": 2}))
    env = dict(os.environ, PYTHONPATH=str(REPO / "tests"), TMAI_IQN_WARMUP="1000", PYTHONIOENCODING="utf-8")
    rd = tmp / "runs" / "A"

    def tests():
        try:
            return [e for e in map(json.loads, (rd / "events.jsonl").read_text().splitlines()) if e["k"] == "test"]
        except (OSError, ValueError):
            return []
    with open(tmp / "out.txt", "w") as out:
        p = subprocess.Popen([sys.executable, "-u", "tm_ai.py", "train"], cwd=tmp, env=env, stdout=out, stderr=out)
        while p.poll() is None and (sum("avg" in e for e in tests()) < 3 or not (rd / "champion.pt").exists()):
            time.sleep(0.5)
        (rd / "STOP").write_text("1")
        p.wait(60)
    text, marks = (tmp / "out.txt").read_text(errors="replace"), [e.get("avg", 0) for e in tests()]
    check("training ends well", p.returncode == 0 and "Traceback" not in text and "test failed" not in text, text[-1500:])
    check("only every second test drives the average", sum(marks) >= 3 and not any(marks[::2]), str(marks))
    check("the last ones do alternate", marks[-4:] in ([0, 1, 0, 1], [1, 0, 1, 0]), str(marks))
    check("the log says so", text.count("calmer network") == sum(marks), text[-1500:])
    return rd


def after(tmp, rd):
    """champion.pt from an averaged test: another run can start from it, Play drives it, a rollback loads it."""
    cfgmod.ROOT = tmp
    b, c = tmp / "runs" / "B", tmp / "runs" / "C"
    b.mkdir(), c.mkdir()
    for f in ("iqn.json", "rewards.json"):
        shutil.copy(rd / f, b)
    base = dict(cfgmod.DEFAULTS, map="fake:400:asphalt", algo="iqn", run="B", test_tries=1)
    cfg = iqn.layout_cfg(dict(base), b, quiet=True)
    meta, old, new = json.loads((b / "iqn.json").read_text()), torch.load(rd / "champion.pt"), torch.load(rd / "latest.pt")["net"]
    net, avg = iqn.make_net(meta.get("net"), meta["n_in"], meta["n_act"]), iqn.AvgNet()
    for sd in (old, new):
        iqn.load_net(net, sd)
        avg.add(flat(net), 0)
    sd, inbox, busy = avg.sd(net), queue.Queue(), types.SimpleNamespace(value=1)
    inbox.put({"sd": sd, "lap_n": 7, "steps": 10 ** 9, "avg": True}), inbox.put(None)
    iqn.test_worker(cfg, b, meta["n_in"], meta["n_act"], inbox, busy)
    ev = [json.loads(x) for x in (b / "events.jsonl").read_text().splitlines() if '"test"' in x]
    check("an averaged test can make the champion", ev and ev[-1]["avg"] == 1 and ev[-1]["promoted"], str(ev))
    check("champion.pt = the network that drove", (b / "champion.pt").exists() and same(torch.load(b / "champion.pt"), sd))

    (b / "champion_actions.json").unlink(missing_ok=True)
    iqn.drive(dict(base))
    play = json.loads((b / "play_result.json").read_text())
    check("Play drives it to the same time", play["ms"] == ev[-1]["ms"], str(play))
    ccfg, dnet, _ = iqn.load_driver(iqn.warm_from_iqn(dict(base, run="C", iqn_warm_run="B"), c), c)
    env = iqn.T.TMEnv(ccfg, c, shorten=False, role="play")
    info = iqn.run_lap(env, dnet, ccfg, None)
    env.close()
    check("a new run starts from it and drives", info["finished"], str(info))

    dim, ctr = meta["n_in"] - 1, np.zeros(7, np.int64)
    buf = iqn.SharedReplay(5000, dim, bits=iqn.bit_cols(cfg))
    wbuf, stop, ready, errq = np.zeros(iqn.flat_size(net), np.float32), threading.Event(), threading.Event(), queue.Queue()
    learner = threading.Thread(target=iqn.learner_proc, args=(
        dict(cfg, _iqn_dev="cpu", iqn_buffer=5000), str(c), dim, meta["n_act"], int(cfg["minirace_s"] * 20), 0.06, buf.names,
        threading.Lock(), ctr, np.zeros(4), wbuf, threading.Lock(), stop, ready, errq))
    shutil.copy(b / "champion.pt", c)
    learner.start()
    ready.wait(30)
    first = (int(ctr[3]), int(ctr[6]))
    (c / "ROLLBACK").write_text("1")
    t = time.time()
    while (c / "ROLLBACK").exists() and time.time() - t < 20:
        time.sleep(0.1)
    stop.set()
    learner.join(30)
    buf.close()
    iqn.load_net(net, sd)
    check("a rollback publishes the champion and counts as a swap", errq.empty() and first == (1, 0) and tuple(ctr[[3, 6]]) == (2, 1)
          and np.array_equal(wbuf, flat(net)), f"{first} {list(ctr)}")


t0 = time.time()
unit()
tmp = Path(tempfile.mkdtemp(prefix="tmai_avg_"))
after(tmp, train(tmp))
shutil.rmtree(tmp, ignore_errors=True)
print(f"{time.time() - t0:.0f} s; " + ("ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED"))
sys.exit(bool(FAILS))
