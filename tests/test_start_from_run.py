"""A new IQN run starts from another run's network (iqn_warm_run, iqn.warm_from_iqn).
Usage: python tests/test_start_from_run.py   (~3 min, fake tickgym; PASS / FAIL lines, exit 1 on failure)"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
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


def unit():
    root = cfgmod.ROOT = Path(tempfile.mkdtemp(prefix="tmai_from_"))
    src, new = root / "runs" / "Old_A", root / "runs" / "New"
    src.mkdir(parents=True), new.mkdir()
    spec = {"arch": "mlp", "hid": 512, "head": "factored", "modes": 4}
    net = iqn.make_net(spec, 10, 84)
    x = np.random.default_rng(0).normal(size=(4096, 10)).astype(np.float32)
    x[:, 3] = 0.0                                        # an input the old map never used
    for _ in range(3):
        net.norm.update(x)
    net.norm.count.fill_(7e7)
    torch.save(net.state_dict(), src / "champion.pt")
    (src / "iqn.json").write_text(json.dumps({"n_in": 10, "n_act": 84, "levels": 21, "modes": 4, "net": spec,
                                              "learner": "linesight", "surf_more": True}))
    cfg = dict(cfgmod.DEFAULTS, algo="iqn", iqn_warm_run="olda", resume=False)
    out = iqn.warm_from_iqn(cfg, new)
    d = torch.load(new / "latest.pt")
    got = iqn.make_net(spec, 10, 84)
    iqn.load_net(got, d["net"])
    t = torch.from_numpy(x[:64])
    check("same decisions as the old AI", torch.equal(net.q(t, grid=True, k=8), got.q(t, grid=True, k=8)))
    t2 = t.clone()
    t2[:, 3] = 1.0
    check("an input the old map never used starts neutral", torch.equal(got.q(t, grid=True, k=8), got.q(t2, grid=True, k=8)))
    check("statistics can follow the new map", float(got.norm.count) <= 1.6e6)
    check("starts late in the schedules", d["steps"] == iqn.WARM_STEPS and out["resume"] is True)
    lay = iqn.layout_cfg(dict(out, iqn_steer_levels=41), new, quiet=True)
    check("takes over the old layout", (lay["_iqn_levels"], lay["_iqn_modes"], lay["_iqn_net"]) == (21, 4, spec))
    check("new-run rewards", json.loads((new / "rewards.json").read_text())["preset"] == "iqn_linesight")

    before = (new / "latest.pt").read_bytes()
    check("a run with a network ignores it", iqn.warm_from_iqn(dict(cfg, resume=True), new)["resume"] is True
          and (new / "latest.pt").read_bytes() == before)
    empty = root / "runs" / "Empty"
    empty.mkdir()
    for name, c, d in (("unknown run", dict(cfg, iqn_warm_run="nope"), empty), ("resume off on a trained run", cfg, new)):
        try:
            iqn.warm_from_iqn(c, d)
            check(f"refuses: {name}", False)
        except SystemExit as e:
            check(f"refuses: {name}", "Nothing was changed" in str(e) and not list(empty.iterdir()), str(e))
    ai, solo = root / "runs" / "_base" / "universal", root / "runs" / "Solo"        # the AI for every map -> one map
    ai.mkdir(parents=True), solo.mkdir()
    torch.save({"net": net.state_dict(), "tgt": net.state_dict(), "steps": 9}, ai / "latest.pt")
    shutil.copy(src / "iqn.json", ai)
    iqn.warm_from_iqn(dict(cfg, iqn_warm_run="universal"), solo)
    check("a run on one map can start from the AI for every map", (solo / "latest.pt").exists())
    check("an AI for every map ignores a run on one map", iqn.warm_from_iqn(dict(cfg, run_type="base"), empty)["resume"] is False
          and not list(empty.iterdir()))
    three = root / "runs" / "_base" / "three"
    three.mkdir()
    iqn.warm_from_iqn(dict(cfg, run_type="base", iqn_warm_run="universal"), three)
    check("a new list of maps can start from another AI for every map", (three / "latest.pt").exists()
          and json.loads((three / "iqn.json").read_text())["warm"] == "universal")
    (src / "champion.zip").write_bytes(b"x")
    check("a PPO run keeps its old meaning", iqn.warm_from_iqn(cfg, empty) is cfg and not list(empty.iterdir()))


def train():
    tmp = Path(tempfile.mkdtemp(prefix="tmai_from_run_"))
    for f in REPO.glob("*.py"):
        shutil.copy(f, tmp)
    env = dict(os.environ, PYTHONPATH=str(REPO / "tests"), TMAI_IQN_WARMUP="3000", PYTHONIOENCODING="utf-8")

    def run(**kw):
        (tmp / "config.json").write_text(json.dumps(dict({"algo": "iqn", "envs": 3, "test_every_laps": 3, "time_limit_min": 2,
                                                          "iqn_resume_fill": 3000}, **kw)))
        p = subprocess.run([sys.executable, "-u", "tm_ai.py", "train"], cwd=tmp, env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=400)
        return p.returncode, p.stdout + p.stderr
    code, out = run(map="fake:1000:asphalt", run="A")
    check("the first run trains", code == 0 and (tmp / "runs" / "A" / "latest.pt").exists(), out[-1500:])
    for i in (1, 2):                                     # the second time it is a normal resume
        code, out = run(map="fake:600:dirt", run="B", iqn_warm_run="A", iqn_steer_levels=41)
        d = torch.load(tmp / "runs" / "B" / "latest.pt", map_location="cpu")
        check(f"new map, start {i}", code == 0 and d["steps"] > iqn.WARM_STEPS and "opt" in d
              and ("starts from the network of 'A'" in out) == (i == 1), out[-1500:])
        check(f"no error in the log, start {i}", "Traceback" not in out and "could not load" not in out
              and "SCRATCH" not in out, out[-1500:])
    check("remembers where it came from", json.loads((tmp / "runs" / "B" / "iqn.json").read_text()).get("warm") == "A")
    ev = [json.loads(x) for x in (tmp / "runs" / "B" / "events.jsonl").read_text().splitlines()]
    laps = [e for e in ev if e["k"] == "lap"][:20]
    check("finishes a map it never saw from the first laps", sum(e["ms"] is not None for e in laps) >= 10,
          str([e["end"] for e in laps]))


unit()
train()
print("ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED")
sys.exit(bool(FAILS))
