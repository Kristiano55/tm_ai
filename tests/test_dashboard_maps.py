"""Dashboard + Discord messages with one AI for every map: nothing of different maps is mixed, and a run on one map looks
as before. Usage: python tests/test_dashboard_maps.py   (no game, no browser)"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
tmp = Path(tempfile.mkdtemp(prefix="tmai_dash_"))
for f in list(REPO.glob("*.py")) + [REPO / "dashboard.html"]:
    shutil.copy(f, tmp)
sys.path[:0] = [str(tmp)]
import numpy as np  # noqa: E402

import config as C  # noqa: E402
import dashboard as D  # noqa: E402

A, B, N = "C:\\Maps\\04 - Drifting.Map.Gbx", "C:\\Maps\\20 - Red Mix.Map.Gbx", "C:\\Maps\\New.Map.Gbx"
a, b, n = map(C.map_slug, (A, B, N))
rd = tmp / "runs" / "_base" / "universal"


def write(folder, events, best=None):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    if best:
        (folder / "best.json").write_text(json.dumps({"champion_ms": best, "first_test_ms": best + 500}))


def lap(m, ms, t, **kw):
    return dict({"k": "lap", "map": m, "ms": ms, "end": "finished" if ms else "stuck", "mid": 0, "x": 1.0 if m == a else 9.0,
                 "z": 2.0, "t": t}, **kw)


test = lambda m, ms, lap_n: {"k": "test", "map": m, "ms": ms, "champ_ms": ms, "lap_n": lap_n, "promoted": True, "rolled_back": False, "t": 9}
ev = [{"k": "start", "t": 1}, lap(b, None, 2), lap(a, 18000, 3, greedy=1), lap(b, 50000, 4), lap(a, None, 5), lap(b, None, 6, mid=1),
      test(a, 17900, 5), {"k": "target", "what": "ghost", "map": b, "t": 7}, lap(a, 17000, 8, greedy=1),
      lap(b, 1, 8, pool=1), {"k": "upd", "u": 1, "steps": 1234, "v": 1.0, "vl": 0.1, "speed": 60, "t": 9}]
write(rd, ev)
write(rd / "maps" / a, [], 17900)
(rd / "maps" / b).mkdir(parents=True)
(rd / "maps" / a / "champion.txt").write_text("0 accel 1")
np.save(rd / "maps" / a / "centerline.npy", np.zeros((5, 3)))
(tmp / "config.json").write_text(json.dumps(dict(
    C.DEFAULTS, run_type="base", algo="iqn", base_name="universal", map=B, run="Learn_Campaign", pb_seconds=33.645, envs=7,
    map_pool=[{"map": A, "pb_file": "", "pb_seconds": 15.398}, {"map": B, "pb_file": "", "pb_seconds": 33.645},
              {"map": N, "pb_file": "", "pb_seconds": 0}])))

s = D.build_state(a)
assert s["shown"] == {"slug": a, "name": "04 - Drifting"}
assert (s["champion_ms"], s["pb_ms"], s["best_lap"], s["finished_pct"], s["tests_wait"]) == (17900, 15398, 17.0, 67, False), s
assert [x[:3] for x in s["laps"]] == [[1, 18.0, 1], [3, 17.0, 1]] and [t["lap_n"] for t in s["tests"]] == [2]    # its own lap numbers
assert [e[0] for e in s["ends"]] == [1.0] and len(s["track"]) == 5 and s["targets"] == [] and s["inputs"]["has_champ"]
assert (s["laps_total"], s["tests_total"], s["steps"], s["run_folder"]) == (6, 1, 1234, "universal")             # the whole AI
r = {x["slug"]: x for x in s["maps"]}
assert (r[a]["champ"], r[a]["pb"], r[a]["typical"], r[a]["fin"], r[a]["laps"], r[a]["tests"]) == (17.9, 15.398, 18.0, 67, 3, 1), r
assert (r[b]["champ"], r[b]["fin"], r[b]["laps"], r[n]["fin"], r[n]["laps"]) == (None, 50, 3, None, 0), r
st = D.Store()                                           # % finish leaves the search cars' laps out
[st._add({"k": "lap", "ms": ms, "mid": 0, "t": 1, **kw}) for ms, kw in ((1, {"search": 1}), (1, {}), (None, {}))]
assert st.finish_rate() == 50 and len(st.laps) == 2 and st.since_test == 2
s = D.build_state("no such map")                         # nothing chosen: the map in Settings
assert s["shown"]["slug"] == b and s["champion_ms"] is None and s["best_lap"] == 50.0 and len(s["targets"]) == 1
assert s["tests_wait"] is False and D.build_state(n)["tests_wait"] is True and D.build_state(n)["laps"] == []
json.dumps(s)

m = D.discord_embed(s, "x", 1)
assert "One AI for 3 maps · `universal` · 7 cars" in m["description"], m
assert "**04 - Drifting** · 17.900 s (+2.502) · 67% finish" in m["description"], m
assert "**20 - Red Mix** · no champion yet · 50% finish" in m["description"] and m["description"].endswith("**New** · no champion yet"), m
assert [f["name"] for f in m["fields"]] == ["Laps", "Speed", "Session"] and len(m["description"]) < 4096
big = dict(s, maps=s["maps"] * 100)
assert len(D.discord_embed(big, "x", 1)["description"]) < 4096

seen = {}
assert D.new_champions(s, seen) == []                    # the dashboard just started: only the times to beat
write(rd / "maps" / b, [], 40000), write(rd / "maps" / a, [], 17000)
s = D.build_state()
assert D.new_champions(s, seen) == [("04 - Drifting", 17.0), ("20 - Red Mix", 40.0)] and D.new_champions(s, seen) == []

assert D.input_text("x", "champion", a) == (200, b"0 accel 1") and D.input_text("x", "best", a)[0] == 404
assert D.input_text("x", "champion", "..") [0] == 404 and D.input_text("x", "other", a)[0] == 400
sent = {}
D.subprocess = type("S", (), {"STDOUT": 1, "Popen": lambda cmd, **k: sent.update(cmd=cmd)})
(rd / "maps" / a / "champion.pt").write_bytes(b"x")
assert D.start("play", slug=a)[0] == 200 and sent["cmd"][-3:] == ["drive", "--map", A], sent    # plays the map that is shown
assert D.start("play", slug=n)[0] == 400

# a run on one map: as before
ev = [{k: v for k, v in e.items() if k != "map"} for e in ev]
write(tmp / "runs" / "one", ev, 17900)
(tmp / "config.json").write_text(json.dumps(dict(C.DEFAULTS, map=A, run="one", pb_seconds=15.398)))
s = D.build_state("anything")
assert s["maps"] is None and s["shown"] is None and (s["champion_ms"], s["pb_ms"], s["best_lap"], s["laps_total"]) == (17900, 15398, 17.0, 6), s
assert [t["lap_n"] for t in s["tests"]] == [5] and len(s["laps"]) == 3
m = D.discord_embed(s, "x", 1)
assert m["description"].startswith("**04 - Drifting** · run `one`") and m["fields"][0] == {
    "name": "Champion", "value": "17.900 s  (+2.502 vs PB)", "inline": False}, m
assert D.new_champions(s, seen) == [] and D.new_champions(dict(s, champion_ms=17000), seen) == [("04 - Drifting", 17.0)]
print("ALL PASSED")
