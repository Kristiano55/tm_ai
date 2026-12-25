"""One AI for many maps (IQN base run): cars and tests go round the maps, everything per map, first drive of a new map,
resume, Play, transfer. Usage: python tests/test_universal.py   (~5 min, fake tickgym; PASS / FAIL lines, exit 1 on failure)"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]
import torch  # noqa: E402

import config as cfgmod  # noqa: E402

FAILS = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f" ({extra})" if extra and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


tmp = Path(tempfile.mkdtemp(prefix="tmai_universal_"))
for f in REPO.glob("*.py"):
    shutil.copy(f, tmp)
(tmp / "pb.txt").write_text("0 accel 1\n")
A, B, C, NEW, NEVER = "fake:1000:asphalt", "fake:600:dirt", "fake:800:grass", "fake:900:dirt", "fake:700:asphalt"
BAD = "fake:500:asphalt"                             # TICK refuses to open this one
entry = lambda m: {"map": m, "pb_file": str(tmp / "pb.txt") if m in (A, NEW) else "", "pb_seconds": 0}
env = dict(os.environ, PYTHONPATH=str(REPO / "tests"), TMAI_IQN_WARMUP="3000", PYTHONIOENCODING="utf-8", TMAI_PROF_S="20",
           TMAI_STAY="600", TICKGYM_FAKE_SESS=str(tmp / "sessions.txt"), TICKGYM_FAKE_BAD=BAD, TICKGYM_FAKE_HICCUP=str(tmp / "hiccup"))
bd = tmp / "runs" / "_base" / "universal"


def run(*args, maps=(A, B, C), **kw):
    (tmp / "config.json").write_text(json.dumps(dict({
        "algo": "iqn", "run_type": "base", "base_name": "universal", "map_pool": [entry(m) for m in maps], "map": A, "envs": 2,
        "test_every_laps": 3, "time_limit_min": 2, "iqn_resume_fill": 3000, "iqn_search_cars": 1, "iqn_search_tries": 2, "iqn_search_s": 1, "iqn_buffer": 30000}, **kw)))
    p = subprocess.run([sys.executable, "-u", "tm_ai.py", *args], cwd=tmp, env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=500)
    return p.returncode, p.stdout + p.stderr


def events():
    return [json.loads(x) for x in (bd / "events.jsonl").read_text().splitlines()]


code = "import sys, cars; assert not {'torch', 'stable_baselines3'} & set(sys.modules)"
check("a car doesn't load torch (~0.25 GB of RAM each)", subprocess.run([sys.executable, "-c", code], cwd=tmp, env=env).returncode == 0)
import tm_ai as T  # noqa: E402

import iqn  # noqa: E402

rd = tmp / "sched"
rd.mkdir()
cf = cfgmod.coerce({"algo": "iqn", "run_type": "base", "map_pool": [entry(m) for m in (A, B, C)]})
pts, new, one = iqn.eps_points(cf), iqn.layout_cfg(cf, rd, quiet=True), iqn.layout_cfg(dict(cf, run_type="map"), rd, quiet=True)
check("new AI for every map: the early phase counts steps per map", new["_sched_x"] == 3 and one["_sched_x"] == 1
      and iqn.per_map(new, 9e6) == 3e6 and iqn.gamma_at(new, 6e6) < 1.0 == iqn.gamma_at(one, 6e6)
      and iqn.sched(pts, iqn.per_map(new, 9e5)) == cf["iqn_eps_mid"])
(rd / "latest.pt").write_bytes(b"")
(rd / "iqn.json").write_text(json.dumps({"n_act": 164, "levels": 41, "modes": 4}))
check("... a run from before keeps counting all maps together", iqn.layout_cfg(cf, rd, quiet=True)["_sched_x"] == 1)
(rd / "iqn.json").write_text(json.dumps({"n_act": 164, "levels": 41, "modes": 4, "sched_x": 7}))
check("... and maps added later don't change it", iqn.layout_cfg(cf, rd, quiet=True)["_sched_x"] == 7)

om = T.OpenMaps(3, 2)
got = [om.take(0, 0), om.take(1, 1)]
BIG = 2**64 - 5                                      # TICK's ids are unsigned 64-bit
om.opened(got[0][1], BIG), om.opened(got[1][1], 22)
check("two cars, two maps", [g[0] for g in got] == [0, 1] and om.any(0) == BIG and om.any(2) == 0, str(got))
k, r, sid = om.take(0, 1)
check("a car skips a map that has a car", (k, sid) == (2, 0), str((k, sid)))
om.opened(r, 33)
check("the next car there gets the map that is still open", om.take(1, 0)[::2] == (0, BIG))
check("a replaced car frees the map its dead one had and gets the one that waited longest", om.take(0, 2)[::2] == (1, 22)
      and not om._rows()[r, 2] and om._rows()[r, 0] == 33)
om = T.OpenMaps(7, 2)                                # 7 maps, 2 cars: every map once before any map again
at, seq = [None, None], []
for i in range(40):
    c = (i * i) % 2 if i > 1 else i                  # not simply in turn
    k, r, _ = om.take(c, (at[c] or 0) + 1, at[c])
    om.opened(r, 100 + k)
    at[c] = k
    seq.append(k)
check("no map waits long: any 9 changes reach all 7", all(len(set(seq[i:i + 9])) == 7 for i in range(len(seq) - 9)), str(seq))
om = T.OpenMaps(2, 5)
got = [om.take(i, i) for i in range(5)] + [om.take(i % 5, i) for i in range(5, 200)]
check("more cars than maps: spread evenly, never out of rows", sorted(int(x) for x in __import__("numpy").bincount(
    [om.take(i, i)[0] for i in range(5)])) == [2, 3])
om = T.OpenMaps(3, 2)                                # TICK refuses map 0
om.refused(0, om.take(0, 0)[1])
check("a refused map is left out", [om.take(0, 0)[0], om.take(1, 0)[0], om.take(0, 0, 1)[0]] == [1, 2, 2])
om = T.OpenMaps(3, 3)                                # a car on every map (2026-12-23: they stayed there for ever)
[om.opened(om.take(i, i)[1], 10 + i) for i in range(3)]
check("nobody to swap with yet", not om.swap() and om.take(0, 1, 0) is None and om.swap())
check("the next car takes the map that was given free", om.take(1, 2, 1)[::2] == (0, 10))
check("... and the waiting car gets that one's map", om.take(0, 1, 0)[::2] == (1, 11) and not om.swap())
check("alone at the end of its wait: back to its own map", om.take(2, 0, 2) is None and om.take(2, 0)[::2] == (2, 12))
fd = Path(tempfile.mkdtemp(prefix="tmai_focus_"))    # driving time by need: map 0 never finishes, 1-7 always, 8 is new
names = [f"m{i}" for i in range(9)]
(fd / "events.jsonl").write_text("".join(json.dumps({"k": "lap", "map": f"m{i % 8}", "greedy": 1, "mid": 0, "ms": 9 if i % 8 else None})
                                         + "\n" for i in range(800)))
om = T.OpenMaps(9, 2)
fo = T.MapFocus(fd, dict.fromkeys(names, 9), om, 3)
check("a map it can't finish gets ~4 x the driving of one it can, a new one more", 3.5 < om.w[0] / om.w[1] < 4 and om.w[8] == 12
      and len(set(om.w[1:8])) == 1, str(list(om.w)))
at, n = [None, None], [0] * 9
for i in range(3000):
    c = i % 2
    k, r, _ = om.take(c, 0, at[c], 1000)
    at[c] = k
    n[k] += 1
    if i == 1500:
        n = [0] * 9
check("... and every map keeps a share", 3 < n[0] / n[1] < 4.2 and n[8] > n[0] and min(n) > 0.03 * sum(n), str(n))
fo.t = 0
fo.add("m1", None)
fo.update(9e9)
check("steps and laps are kept for the next start", (d := json.loads((fd / "driving.json").read_text()))["m8"][0] == om.done[8] > 0
      and d["m1"][0] > 1_500_000 and d["m1"][1].endswith("90") and om.w[1] > om.w[2])
fo.records = {"m1": 10_000, "m2": None}
check("a slow finish counts less than one at the record's pace", [fo.mark("m1", t) for t in (None, 14_000, 11_000, 9_900)] == list("0159")
      and fo.mark("m2", 99_000) == "9")
om = T.OpenMaps(9, 2)
fo = T.MapFocus(fd, dict.fromkeys(names, 9), om, 0)
check("focus 0: every map the same", set(om.w) == {1.0})

om, shut = T.OpenMaps(6, 1, 3), []                   # 6 maps, TICK keeps 3 of them open
om._shut = shut.append
rows = []
for i in range(8):
    k, r, sid = om.take(0, i, i - 1)
    rows.append((k, sid))
    om.opened(r, sid or 100 + i)
    __import__("time").sleep(0.002)
    if i == 5:
        om.any(3)                                    # a test drives map 3 (the car leaves it later): 4 and 5 go first
check("over the limit: the map nobody used for longest is closed", shut == [100, 101, 102, 104, 105], str((shut, rows)))
check("... and never more than that open", int((om._rows()[:, 1] > 0).sum()) == 3 and [k for k, _ in rows] == [0, 1, 2, 3, 4, 5, 0, 1])


def sessions():
    rows = [x.split(" ", 2) for x in (tmp / "sessions.txt").read_text().splitlines()]
    return [r[2] for r in rows if r[0] == "open"], {r[1] for r in rows if r[0] == "open"} ^ {r[1] for r in rows if r[0] == "close"}


slug = {m: cfgmod.map_slug(m) for m in (A, B, C, NEW, NEVER)}
gone = str(tmp / "gone.Map.Gbx")
code, out = run("train", maps=(A, B, C, gone))
check("trains", code == 0 and "Traceback" not in out and "stopped" not in out.lower().replace("stopped: time limit", ""), out[-2500:])
check("a map file that is gone is left out", "Map left out" in out and "One AI for 3 maps" in out, out[:1500])
check("no first drive without a network", "Transfer" not in out)
ev = events()
laps = {m: sum(e["k"] == "lap" and e.get("map") == slug[m] for e in ev) for m in (A, B, C)}
check("early phase stretched by the 4 maps in the list, kept with the run", "5e-5 at 12M" in out
      and json.loads((bd / "iqn.json").read_text()).get("sched_x") == 4, out[:3000])
check("drives every map", min(laps.values()) >= 5, str(laps))
check("the search car goes round too", len({e["map"] for e in ev if e["k"] == "lap" and e.get("search")}) >= 2)
opens, left = sessions()
seq = [e["map"] for e in ev if e["k"] == "lap" and e.get("search")]      # the search car's maps, lap by lap
check("cars change maps without opening them again in TICK", sorted(opens) == sorted([A, A, B, C])     # A: + its PB trace
      and sum(a != b for a, b in zip(seq, seq[1:])) >= 3, str((opens, seq)))
check("every map is closed at the end", not left and "no longer has this map" not in out, str(left))
check("one network, no champion or best lap of all maps mixed", (bd / "latest.pt").exists()
      and not (bd / "champion.pt").exists() and not (bd / "best.json").exists() and not (bd / "adapt.json").exists())
check("rewards frozen once for all maps", (bd / "rewards.json").exists() and not list((bd / "maps").glob("*/rewards.json")))
steps = torch.load(bd / "latest.pt", map_location="cpu")["steps"]

n_ev = len(ev)
(tmp / "hiccup").write_text("")                      # the first step fails: until 2026-12-24 that ended the whole training
code, out = run("train", maps=(A, B, C, NEW, BAD))
check("a lost connection and a map TICK refuses don't stop it", not (tmp / "hiccup").exists() and "TICK can't open this map" in out
      and any(e.get("map") == slug[NEW] for e in events()[n_ev:]), out[-2500:])
check("resumes with a map more", code == 0 and "Resumed IQN from latest.pt" in out and "Traceback" not in out
      and torch.load(bd / "latest.pt", map_location="cpu")["steps"] > steps, out[-2500:])
tr = [e for e in events()[n_ev:] if e["k"] == "transfer"]
check("only the new map gets a first drive, before training", [e["map"] for e in tr] == [slug[NEW]]
      and events()[n_ev]["k"] == "transfer", str(tr))
check("... with a result", tr and (tr[0]["best"]["finished"] or 0 <= tr[0]["best"]["progress"] <= 1), str(tr))
check("and is trained after that", any(e["k"] == "lap" and e.get("map") == slug[NEW] for e in events()[n_ev:]))

tested = {e["map"] for e in events() if e["k"] == "test"}
check("tests more than one map", len(tested) >= 2, str(tested))
champs = [m for m in (A, B, C, NEW) if (bd / "maps" / slug[m] / "best.json").exists()
          and json.loads((bd / "maps" / slug[m] / "best.json").read_text()).get("champion_ms")]
check("a champion per map", len(champs) >= 2 and all((bd / "maps" / slug[m] / "champion.pt").exists() for m in champs), str(champs))
code, out = run("transfer", "--map", NEVER)
check("drives a map it never trained on", code == 0 and "Transfer score" in out and "Note:" not in out
      and not (bd / "maps" / slug[NEVER]).exists(), out[-1500:])
m = champs[0]
code, out = run("drive", map=m)
res = json.loads((bd / "maps" / slug[m] / "play_result.json").read_text())
check("Play drives the champion of the map in Settings", code == 0 and res["finished"]
      and res["ms"] == json.loads((bd / "maps" / slug[m] / "best.json").read_text())["champion_ms"], out[-1500:])
n_ev, n_open = len(events()), len(sessions()[0])
code, out = run("train", maps=(A, B, C), envs=3)
new = [e for e in events()[n_ev:] if e["k"] == "lap"]
seq = [e["map"] for e in new if e.get("search")]
check("as many cars as maps: they swap, no map is opened twice", code == 0 and "Traceback" not in out and len(set(seq)) >= 2
      and all(any(e["map"] == slug[m] and not e.get("search") for e in new) for m in (A, B, C))
      and len(sessions()[0]) - n_open == 3, str((len(sessions()[0]) - n_open, seq, out[-1500:])))
for name, kw in (("PPO", dict(algo="ppo")), ("IQN v2", dict(algo="iqn2")), ("no maps", dict(maps=()))):
    code, out = run("train", **kw)
    check(f"refuses: {name}", code != 0 and "Traceback" not in out, out[-500:])
print("ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED")
sys.exit(bool(FAILS))
