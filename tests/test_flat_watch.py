"""The learning rate drops by itself once the usual lap stops improving (guard.FlatWatch, iqn.lr_hold, lr_drop in latest.pt).
Usage: python tests/test_flat_watch.py   (~1 min, fake tickgym; PASS / FAIL lines, exit 1 on failure)"""
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]
import torch  # noqa: E402

import config as cfgmod  # noqa: E402
import iqn  # noqa: E402
import tm_ai as T  # noqa: E402
from guard import FlatWatch  # noqa: E402

FAILS = []
M = 1_000_000
CAELID = [47.64, 45.92, 45.48, 44.95, 44.87, 44.88, 44.79, 44.75, 44.75, 44.75]     # medians per 1M steps, from 3M


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f" ({extra})" if extra != "" and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def laps(medians, seed=0, per_m=200, fin=0.9, sd=0.5, start=3 * M):
    """[(steps, ms or None)]: per_m no-random laps per 1M steps."""
    r = random.Random(seed)
    return [(start + int((k + (j + 1) / per_m) * M), round(1000 * r.gauss(med, sd)) if r.random() < fin else None)
            for k, med in enumerate(medians) for j in range(per_m)]


def drive(rows, w=None, drop=(0, 0)):
    """Laps one by one with a check after each, as in training: [(steps, new drop, ms, line)] of every change, the drop at the end."""
    w, out = w or FlatWatch(True, 60), []
    for s, ms in rows:
        w.add(s, ms)
        hit = w.check(s, *drop)
        if hit:
            drop = hit[:2]
            out.append((s, *hit))
    return out, drop


def _full(rows):
    w = FlatWatch(True, 60)
    for q in rows:
        w.add(*q)
    return w


def events(rows):
    """The same laps as events.jsonl holds them: the steps only in an "upd" event now and then."""
    out = []
    for j, (s, ms) in enumerate(rows):
        if j % 5 == 0:
            out.append({"k": "upd", "steps": s, "v": 6.0})
        out += [{"k": "lap", "ms": ms, "mid": 0, "greedy": 1}, {"k": "lap", "ms": 9000, "mid": 1, "greedy": 1}, {"k": "lap", "ms": 9000, "mid": 0}]
    return out


def watch():
    hits = [drive(laps(CAELID, seed))[0] for seed in range(10)]
    check("Caelid: drops once, between 8M and 11M steps", all(len(h) == 1 and 8 * M < h[0][0] < 11 * M and h[0][1] == h[0][0] for h in hits),
          [[x[0] for x in h] for h in hits])
    check("the log line says it in lap times (10 % not finished: a bit above the 44.87 s of the finished ones)", "(45.0" in hits[0][0][3] and "stopped improving" in hits[0][0][3], hits[0])
    for name, rows in (("still improving 0.7 % per 1M steps", laps([50 * 0.993 ** k for k in range(12)])),
                       ("got worse", laps([45 * 1.02 ** k for k in range(12)])),
                       ("30 % finishing", laps([45.0] * 12, fin=0.3)),
                       ("too few laps", laps([45.0] * 12, per_m=35)),
                       ("before 6M steps", laps([45.0] * 3))):
        check(f"no drop: {name}", not drive(rows)[0], drive(rows)[0])
    flat = laps([45.0] * 9)
    check("no drop: setting off / the schedule's own drop comes first", not drive(flat, FlatWatch(False, 60))[0] and not drive(flat, FlatWatch(True, 6))[0])

    rows = laps([45.0] * 5 + [44.6] * 4 + [44.6 * 0.82] * 8)      # flat, better from the drop itself, then a new trick
    out, drop = drive(rows)
    check("1 % faster after the drop is the drop's own work, 18 % faster is a trick: normal schedule again",
          len(out) >= 2 and out[0][1] > 0 and out[1][1] == 0 and 12 * M < out[1][0] < 14 * M and "17%" in out[1][3], out)
    steady = [(q, ms) for q, ms in laps([45.0] * 5, fin=0.6, sd=2.0)] + laps([45.0] * 5, start=8 * M, fin=0.95, sd=2.0)
    out2, drop2 = drive(steady, drop=(int(7.9 * M), round(FlatWatch.median(_full(steady[:980]), int(7.9 * M), 0.1))))
    check("60 -> 95 % finishing after the drop is steadier driving, not a trick", not out2 and drop2[0], out2)
    slow = laps([45 * 0.996 ** k for k in range(20)], start=8 * M)
    check("0.4 % per 1M steps after the drop adds up to 3 %, but is no trick", not drive(slow, drop=(int(7.9 * M), 44400))[0])
    check("... and it drops again once that is flat", len(out) == 3 and out[2][0] > out[1][0] + 2 * M and drop[0] == out[2][0], out)


def seeding():
    rows = laps(CAELID)
    at = drive(rows)[0][0][0]
    cut = next(j for j, r in enumerate(rows) if r[0] >= at - 0.3 * M)
    f = Path(tempfile.mkdtemp(prefix="tmai_flat_")) / "events.jsonl"
    lines = [json.dumps(e) for e in events(rows[:cut])]
    for j in (0, 7, 900):
        lines[j] = lines[j][:20] + "\x00" + lines[j + 1]                              # broken lines, as in universal_2's file
    f.write_text("\n".join(lines) + '\n17\n{"k": "lap", "ms": 4', encoding="utf-8")
    for name, src in (("file with broken lines", f), ("events", events(rows[:cut]))):
        w = FlatWatch(True, 60)
        w.seed(src, rows[cut][0])
        out = drive(rows[cut:], w)[0]
        check(f"a restart 0.3M steps before the drop changes nothing ({name})", len(out) == 1 and abs(out[0][0] - at) <= 0.4 * M, (at, out))
    w = FlatWatch(True, 60)
    w.seed(f.parent / "nothing.jsonl", 9 * M)
    check("no events file: starts empty", not w.laps)

    old, new = events(rows), events(laps([46.0] * 2, per_m=100, start=5 * M))
    w.seed(old + new, 7 * M)
    check("went back to 5M steps: the laps after it are void", [m for s, m in w.laps if s > 5.05 * M] ==
          [e["ms"] or math.inf for e in new if e["k"] == "lap" and e.get("greedy") and not e["mid"]][5:] and w.laps[-1][0] <= 7 * M, len(w.laps))
    w = FlatWatch(True, 60)
    w.seed(old, 4 * M)
    check("laps beyond the network's own steps don't count", len(w.laps) > 150 and max(s for s, _ in w.laps) <= 4 * M)
    for h in (8, 60):                          # driven at 1e-5 after an old hold of 8M: says nothing about 5e-5
        w = FlatWatch(True, 60)
        w.seed([{"k": "start", "cfg": {"iqn_lr_hold_m": h}}] + old, 13 * M)
        check(f"laps after that session's own iqn_lr_hold_m ({h}M) don't count", all(s < h * M for s, _ in w.laps) and len(w.laps) > 100, len(w.laps))
    for e in ({"k": "collapse"}, {"k": "swap"}, {"k": "lr", "drop": 0, "ms": 1}):
        w = FlatWatch(True, 60)
        w.seed(old + [e], 20 * M)
        check(f"starts over after {e}", not w.laps)


def schedule():
    cfg, ctr = dict(cfgmod.DEFAULTS, iqn_lr_hold_m=60), [0] * 7
    lr = lambda s: iqn.lr_at("linesight", s, iqn.lr_hold(cfg, ctr))
    near = lambda a, b: abs(a - b) < 1e-3 * b
    check("no drop: 5e-5 until iqn_lr_hold_m", near(lr(30 * M), 5e-5) and iqn.lr_hold(cfg, ctr) == 60)
    ctr[4], ctr[5] = 9_400_000, 44870
    check("no jump at the drop", near(lr(9_400_000), 5e-5) and near(lr(9_401_000), 5e-5) and near(lr(9_000_000), 5e-5))
    check("1e-5 3M steps later, then it stays", near(lr(10_900_000), math.sqrt(5e-5 * 1e-5)) and near(lr(12_400_000), 1e-5) and near(lr(50 * M), 1e-5))
    ctr[4] = 0
    check("cancelled: 5e-5 again", near(lr(12 * M), 5e-5))
    ctr[4] = 11 * M
    check("iqn_lr_hold_m stays the latest moment", iqn.lr_hold(dict(cfg, iqn_lr_hold_m=8), ctr) == 8)
    check("setting: on by default, text accepted", cfgmod.DEFAULTS["iqn_lr_auto"] is True and cfgmod.coerce({"iqn_lr_auto": "false"})["iqn_lr_auto"] is False)

    root = cfgmod.ROOT = Path(tempfile.mkdtemp(prefix="tmai_flat_from_"))
    src, new = root / "runs" / "Old", root / "runs" / "New"
    src.mkdir(parents=True), new.mkdir()
    spec = {"arch": "mlp", "hid": 512, "head": "factored", "modes": 4}
    sd = iqn.make_net(spec, 10, 84).state_dict()
    torch.save({"net": sd, "tgt": sd, "steps": 12 * M, "learner": "linesight", "lr_drop": [9 * M, 44870]}, src / "latest.pt")
    (src / "iqn.json").write_text(json.dumps({"n_in": 10, "n_act": 84, "levels": 21, "modes": 4, "net": spec, "learner": "linesight"}))
    iqn.warm_from_iqn(dict(cfgmod.DEFAULTS, algo="iqn", iqn_warm_run="Old"), new)
    check("a run started from it begins without the drop", "lr_drop" not in torch.load(new / "latest.pt")
          and "drop" not in (new / "iqn.json").read_text())


def training():
    """Fake training: a run that is flat at 10M steps drops, a restart goes on with it, champion.pt starts without it."""
    tmp = Path(tempfile.mkdtemp(prefix="tmai_flat_run_"))
    for f in REPO.glob("*.py"):
        shutil.copy(f, tmp)
    rd = tmp / "runs" / "A"
    pt, ev = rd / "latest.pt", rd / "events.jsonl"
    env = dict(os.environ, PYTHONPATH=str(REPO / "tests"), TMAI_IQN_WARMUP="3000", TMAI_ADAPT_S="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")

    def run(until, **kw):
        """Train until until(log so far) is true, then Stop: the log and latest.pt."""
        (tmp / "config.json").write_text(json.dumps(dict({"algo": "iqn", "map": "fake:1000:asphalt", "run": "A", "envs": 2, "iqn_search_cars": 0,
                                                          "test_every_laps": 9999, "time_limit_min": 3, "iqn_lr_hold_m": 60, "iqn_resume_fill": 0}, **kw)))
        out = tmp / "out.txt"
        with open(out, "w") as fh:
            p = subprocess.Popen([sys.executable, "tm_ai.py", "train"], cwd=tmp, env=env, stdout=fh, stderr=fh)
        try:
            text = lambda: out.read_text(encoding="utf-8", errors="replace")
            t0 = time.time()
            while p.poll() is None and time.time() - t0 < 100 and not until(text()):
                time.sleep(0.2)
            (rd / "STOP").write_text("stop")
            p.wait(60)
        finally:
            p.kill()
        s = text()
        check("  no error in the log", "Traceback" not in s and p.returncode == 0, s[-1500:])
        return s, torch.load(pt, map_location="cpu")

    said = "The usual lap stopped improving"
    s, d = run(lambda s: "Training started" in s)
    check("new run: no drop, the start line says what applies", "lr_drop" not in d and "held to 60M or until the usual lap stops improving, 1e-5" in s, s[-1500:])
    torch.save(dict(d, steps=10 * M), pt)
    with open(ev, "a") as f:
        f.writelines(json.dumps(e) + "\n" for e in events(laps([13.6] * 7, sd=0.1)))
    s, d = run(lambda s: said in s)
    drop = d.get("lr_drop")
    check("flat: it drops at the step it is at, right after the start", s.count(said) == 1 and drop and 10 * M <= drop[0] <= d["steps"]
          and abs(drop[1] - 13480) < 50, (drop, s[-1500:]))
    check("the copy per million steps has it too", torch.load(rd / "states" / "latest_0010M.pt", map_location="cpu").get("lr_drop") == drop)
    check("one event for it", [(e["drop"], e["ms"]) for e in map(json.loads, open(ev)) if e["k"] == "lr"] == [tuple(drop or ())])

    drop = [10 * M - 1_500_000, 13600]                               # halfway down
    torch.save(dict(d, steps=10 * M, lr_drop=drop), pt)
    T.write_json(rd / "best.json", {"champion_ms": 13600})
    T.write_json(rd / "adapt.json", {"exit_s": 0.0, "fail_x": 1.0, "n": 1, "best": {"0": 13000}})
    n = sum(1 for _ in open(ev))
    s, d = run(lambda s: any('"upd"' in x for x in list(open(ev))[n:]))
    check("a restart goes on with it", d.get("lr_drop") == drop and said not in s and "held to 8.5M when the usual lap stopped improving, 1e-5 at 11.5M" in s,
          (d.get("lr_drop"), s[-1500:]))
    want = iqn.lr_at("linesight", d["steps"], 8.5)
    got = [d["opt"]["param_groups"][0]["lr"], next(json.loads(x)["lr"] for x in reversed(list(open(ev))) if '"upd"' in x)]
    check("the learner uses the lower LR, the log shows it", 1.9e-5 < want < 2.3e-5 and all(abs(x / want - 1) < 0.03 for x in got), (want, got))
    os.environ["TMAI_ADAPT_S"] = "1"
    a = T.Adapt(rd, dict(cfgmod.DEFAULTS, _iqn_horizon="minirace"))
    check("the rewards don't move any more", a.exit_s == 0.0 and a.fail_x == 1.0)
    a.update(13600, None, now=time.time() + 9999)
    check("... (they would have)", a.exit_s > 0, a.exit_s)

    s, d = run(lambda s: "Training started" in s, iqn_lr_auto=False)
    check("setting off: the normal schedule", "lr_drop" not in d and "held to 60M, 1e-5 at 63M" in s, s[-1500:])
    torch.save(d["net"], rd / "champion.pt")
    for f in (pt, rd / "latest.prev.pt", ev):
        f.unlink(missing_ok=True)
    s, d = run(lambda s: "Training started" in s)
    check("from champion.pt: without the drop", "Resumed IQN from champion.pt" in s and "or until the usual lap stops improving" in s and "lr_drop" not in d, s[-1500:])


watch()
seeding()
schedule()
training()
print("ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED")
sys.exit(bool(FAILS))
