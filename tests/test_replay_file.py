"""The driving memory survives a restart (replay.bin: iqn.SharedReplay.save / load, save_memory, load_memory).
Usage: python tests/test_replay_file.py   (~3 min, fake tickgym; PASS / FAIL lines, exit 1 on failure)"""
import json
import os
import re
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
DIM, BITS = 40, ((5, 16), (20, 33))                          # 24 of 40 inputs are on/off = 3 bytes
META = {"format": 1, "dim": DIM, "bits": BITS, "weights": {"w_progress": 0.03}, "steps": 5_000_000}


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f" ({extra})" if extra and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def filled(cap, rows, bits=BITS):
    """A memory after `rows` experiences; experience number j has action j."""
    buf, rng = iqn.SharedReplay(cap, DIM, bits=bits), np.random.default_rng(0)
    obs = [frame(rng) for _ in range(rows + 3)]              # the end of one is the start of the one 3 later, as in driving
    for j in range(rows):
        buf.pm[0] = 1 + j / 7
        k = j % iqn.N_STEP + 1
        buf.add(obs[j], j, rng.normal(size=k), k, obs[j + 3], j % 3, 0.06)
    return buf


def frame(rng):
    o = rng.normal(size=DIM).astype(np.float32)
    for a, b in BITS:
        o[a:b] = rng.random(b - a) > 0.5
    return o


def drive(buf, rows, seed=0, share=1.0, plain=None):
    """rows experiences of one long lap (3-step: the end of one is the start of the one 3 later); 1 - share of them end elsewhere."""
    rng = np.random.default_rng(seed)
    obs = [frame(rng) for _ in range(4)]
    for j in range(rows):
        row = (obs[0], j % 164, rng.normal(size=3), 3, obs[3] if rng.random() < share else frame(rng), j % 3, 0.06)
        for x in (buf, plain):
            if x is not None:
                x.add(*row)
        obs = obs[1:] + [frame(rng)]


def once():
    """Each observation is stored once, and what comes out is exactly what the old memory (two per experience) gives."""
    for name, bits in (("bits", BITS), ("plain", ())):
        for share in (1.0, 0.7, 0.0):                        # 0.0: nothing is shared, twice as many observations as expected
            a, p = iqn.SharedReplay(300, DIM, bits=bits), iqn.Replay(300, DIM)
            v, ok, few = iqn.SharedReplay(300, DIM, names=a.names, bits=bits), True, 300       # v: the learner's view
            for part in range(60):
                drive(a, 41, part, share, p)
                live = np.flatnonzero(a.p[:a.n] > 0)         # priority 0 = went early, never picked
                ok &= all(np.array_equal(x, y) for x, y in zip(v.sample_raw(0, live), p.sample_raw(0, live)))
                used = np.bincount(np.append(a.at[:a.n], a.at2[:a.n]), minlength=len(a.uses))
                ok &= np.array_equal(used, a.uses) and len(a.recent) == len(a.key)
                few = min(few, len(live)) if a.n == 300 else few
            check(f"{name}, {share:.0%} shared: same as before", ok)
            check(f"{name}, {share:.0%} shared: room for {few} of 300", few == 300 if share == 1 else few > (180 if share == 0 else 250))
            v.close(), a.close()
    old = 2 * (2 * 319 + 68) + 41
    now = iqn.replay_bytes(1_000_000, 863, ((200, 506), (541, 779))) / 1e6
    check(f"{now:.0f} bytes per experience instead of {old}", now < 0.54 * old)


def same(a, b, ia, ib):
    """Rows ia of a = rows ib of b, in every stored array and as the learner reads them."""
    return (all(x[ia].tobytes() == b.raw[f][ib].tobytes() for f, x in a.raw.items() if f not in ("at", "at2"))
            and all(np.array_equal(x, y) for x, y in zip(a.sample_raw(0, ia), b.sample_raw(0, ib))))


def unit():
    tmp = Path(tempfile.mkdtemp(prefix="tmai_mem_"))
    f, iqn.SharedReplay.PIECE = tmp / "replay.bin", 500      # bytes: several pieces per array
    for name, bits in (("bits", BITS), ("plain", ())):
        for what, cap, rows, cap2 in (("part full", 100, 60, 100), ("wrapped", 100, 230, 100), ("into a larger one", 100, 230, 150),
                                      ("into a smaller one", 100, 230, 40), ("part full into a smaller one", 100, 60, 40)):
            a, b = filled(cap, rows, bits), iqn.SharedReplay(cap2, DIM, bits=bits)
            saved, got = a.save(f, META), b.load(f, dict(META, steps=5_200_000))
            n, m = min(cap, rows), min(cap, rows, cap2)
            new = np.arange(rows - m, rows)                  # the newest m experiences, by number
            check(f"{name}, {what}: the newest experiences, oldest first", (saved, got, b.n, b.i) == (n, m, m, m % cap2)
                  and b.a[:m].tolist() == new.tolist() and same(a, b, new % cap, np.arange(m)) and b.pm[0] == a.pm[0],
                  str((saved, got, b.n, b.i)))
            b.add(np.zeros(DIM), 999, [1.0], 1, np.zeros(DIM), 0, 0.0)
            check(f"{name}, {what}: driving goes on after them", b.a[m % cap2] == 999 and b.n == min(m + 1, cap2))
            a.close(), b.close()
    a, b = iqn.SharedReplay(300, DIM, bits=BITS), iqn.SharedReplay(120, DIM, bits=BITS)         # as in driving: shared observations
    drive(a, 1000)
    a.save(f, META), b.load(f, META)
    check("shared observations: the newest that fit, still stored once", b.n == 120 and b.top == 123
          and same(a, b, np.arange(880, 1000) % 300, np.arange(120)), str((b.n, b.top)))
    drive(a, 200, 7), drive(b, 200, 7)
    check("... and driving goes on in the loaded one", same(a, b, np.arange(1080, 1200) % 300, (np.arange(200, 320)) % 120))
    a.close(), b.close()
    check("no temporary file left", [x.name for x in tmp.iterdir()] == ["replay.bin"])

    a = filled(100, 230)
    a.save(f, META)
    good = f.read_bytes()
    a.close()
    for what, data, meta, bits, word in (
            ("other reward weights", good, dict(META, weights={"w_progress": 0.05}), BITS, "weights"),
            ("other inputs", good, META, (), "rows"),
            ("300,001 steps away", good, dict(META, steps=5_300_001), BITS, "steps"),
            ("cut off in the rows", good[:-1], META, BITS, "complete"),
            ("cut off in the header", good[:50], META, BITS, ""),
            ("empty", b"", META, BITS, ""), ("rubbish", os.urandom(5000), META, BITS, "")):
        f.write_bytes(data)
        b = iqn.SharedReplay(100, DIM, bits=bits)
        try:
            b.load(f, meta)
            why = None
        except Exception as e:
            why = str(e)
        b.add(np.ones(DIM), 7, [1.0], 1, np.ones(DIM), 0, 0.0)
        check(f"refused: {what}", why is not None and word in why and b.n == 1 and b.a[0] == 7, repr(why))
        iqn.load_memory(b, tmp, meta)                        # the same through training's own call: a message, file gone
        check(f"never stops training, file deleted: {what}", b.n == 1 and not f.exists())
        b.close()
    f.write_bytes(good)
    b = iqn.SharedReplay(100, DIM, bits=BITS)
    iqn.load_memory(b, tmp, dict(META, steps=0))
    check("a training from zero doesn't take it", b.n == 0 and not f.exists())
    b.close()

    a, usage = filled(100, 50), shutil.disk_usage
    shutil.disk_usage = lambda p: usage(p)._replace(free=4_900_000_000)
    iqn.save_memory(a, tmp, META)
    shutil.disk_usage = usage
    check("disk nearly full: not saved", not f.exists())
    fsync, os.fsync = os.fsync, lambda fd: (_ for _ in ()).throw(OSError("disk error"))
    iqn.save_memory(a, tmp, META)
    os.fsync = fsync
    check("write error: a message, nothing left behind", not list(tmp.iterdir()))
    a.close()

    cfg = dict(cfgmod.DEFAULTS, algo="iqn", iqn_resume_fill=100000, iqn_buffer=600000)
    check("a small loaded memory keeps refilling", not iqn.learn_ready(30000, True, cfg) and iqn.learn_ready(100000, True, cfg))


def train():
    tmp = Path(tempfile.mkdtemp(prefix="tmai_mem_run_"))
    for f in REPO.glob("*.py"):
        shutil.copy(f, tmp)
    env = dict(os.environ, PYTHONPATH=str(REPO / "tests"), TMAI_IQN_WARMUP="3000", OMP_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
    mem = tmp / "runs" / "A" / "replay.bin"

    def run(**kw):
        (tmp / "config.json").write_text(json.dumps(dict({"algo": "iqn", "map": "fake:1000:asphalt", "run": "A", "envs": 2,
                                                          "test_every_laps": 3, "time_limit_min": 1, "iqn_buffer": 20000,
                                                          "iqn_resume_fill": 4000, "iqn_search_cars": 0, "iqn_net": "classic"}, **kw)))
        p = subprocess.run([sys.executable, "-u", "tm_ai.py", "train"], cwd=tmp, env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=400)
        return p.returncode, p.stdout + p.stderr

    def rows(out, what):
        m = re.search(rf"([\d:]{{8}}) Driving memory {what}: ([\d,]+) experiences", out)
        return (sum(int(x) * y for x, y in zip(m[1].split(":"), (3600, 60, 1))), int(m[2].replace(",", ""))) if m else (0, 0)

    def state():
        d = torch.load(tmp / "runs" / "A" / "latest.pt", map_location="cpu")
        return d["steps"], max(float(x["step"]) for x in d["opt"]["state"].values())

    code, out = run()
    saved = rows(out, "saved")[1]
    check("the first run saves its memory", code == 0 and saved >= 4000 and mem.exists() and "loaded" not in out, out[-1500:])
    net1 = state()
    code, out = run()
    t, got = rows(out, "of the last session loaded")
    m = re.search(r"([\d:]{8}) Resume: replay memory refilled \(([\d,]+) experiences\), learning again", out)
    ready = sum(int(x) * y for x, y in zip(m[1].split(":"), (3600, 60, 1))) if m else 1e9
    print(f"saved {saved:,}, loaded {got:,}, learning again {ready - t:g} s later with {m and m[2]} experiences")
    check("the resume loads all of it", code == 0 and got == saved, out[-1500:])
    check("it learns within seconds, without driving a new memory first", ready - t <= 5, out[-1500:])
    check("saved again at the next stop", rows(out, "saved")[1] >= got and mem.exists(), out[-1500:])
    check("no error in the log", "Traceback" not in out and "Error" not in out, out[-1500:])
    (s1, u1), (s2, u2) = net1, state()
    print(f"{u2 - u1:g} updates in {s2 - s1:,} steps")
    check("it learned, without a catch-up burst (at most 16 x the steps driven)", 0 < (u2 - u1) * iqn.BATCH <= (s2 - s1) * 16 + iqn.BATCH)
    code, out = run(iqn_nstep=2)
    check("another setting: refused with the reason, trains on", code == 0 and "not used (made with other settings: nstep, rows)" in out
          and "learning again" in out, out[-1500:])


once()
unit()
train()
print("ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED")
sys.exit(bool(FAILS))
