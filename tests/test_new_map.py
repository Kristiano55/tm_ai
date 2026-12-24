"""new_map.py without web or game: python tests/test_new_map.py"""
import json
import struct
import sys
import tempfile
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import config as C
import new_map as N

# --- the ghost format
assert N.lzo_unpack(bytes([20]) + b"abc" + bytes([104, 0, 17, 0, 0]), 7) == b"abcabca"      # copy overlapping itself


def pack(ticks, keys={}):
    """Per 10 ms tick (steer, gas, brake) or None = unchanged; the first tick says "vehicle". keys: tick -> button bits."""
    bits = []
    put = lambda v, n: bits.extend(v >> k & 1 for k in range(n))
    for i, t in enumerate(ticks):
        put(int(i > 0 and i not in keys), 1)
        if i == 0 or i in keys:
            put(0, 1), put(2 | sum(1 << b for b in keys.get(i, ())), 34)
        put(1, 1)                                    # mouse unchanged
        put(int(t is None), 1)
        if t:
            put(t[0] & 255, 8), put(t[1], 1), put(t[2], 1)
    return sum(b << k for k, b in enumerate(bits)).to_bytes((len(bits) + 7) // 8, "little")


def ghost(ms, ticks, keys={}):
    d = pack(ticks, keys)
    block = lambda cid, x: struct.pack("<I", cid) + b"PIKS" + struct.pack("<I", len(x)) + x
    body = (block(0x03092005, struct.pack("<i", ms))
            + block(0x0309201D, struct.pack("<IIIiiII", 4, 1, 12, 0, -20, len(ticks), len(d)) + d)
            + block(0x03092025, struct.pack("<III", 1, 77, 0)))
    return b"GBX" + struct.pack("<H", 6) + b"BUUR" + struct.pack("<IIII", 0x03092000, 0, 1, 0) + body


G = ghost(5000, [(0, 1, 0), None, (-127, 1, 0), None, (127, 0, 1)])
assert N.ghosts(G) == [(5000, "0 seed 77\n-20 accel 1\n0 steer -127\n20 accel 0\n20 brake 1\n20 steer 127\n")]
# action keys: 2 (40 %) pressed while steering, let go, pressed again = off, then 3 (60 %) replaces 1 (20 %)
K = ghost(5000, [(-127, 1, 0), None, None, None, None, None, (0, 1, 0), (64, 1, 0)], {1: (17, 10), 2: (), 3: (17,), 4: (15, 7), 5: (19,)})
assert N.ghosts(K) == [(5000, "0 seed 77\n-20 accel 1\n-20 steer -127\n-10 steer -0.400000\n10 steer -127\n20 steer -0.200000\n"
                              "30 steer -0.600000\n40 steer 0\n50 steer 0.302362\n")], N.ghosts(K)
assert N.map_id(" https://trackmania.exchange/mapshow/78349 ") == N.map_id("78349") == 78349
for bad in ("", "abc", "1 2", "https://example.com/78349"):
    try:
        N.map_id(bad)
        raise SystemExit(f"accepted {bad!r}")
    except N.Stop:
        pass

# --- the whole tool with a made-up site
tmp = Path(tempfile.mkdtemp())
C.ROOT, C.CONFIG_PATH, N.CONTACT = tmp, tmp / "config.json", tmp / "runs" / "contact.txt"
(tmp / "runs").mkdir()
START = {"map": "old", "run": "old", "pb_file": "old.txt", "pb_seconds": 9.0, "maps_folder": str(tmp / "maps"), "envs": 3,
         "max_lap_seconds": 6}
MAP = b"GBX map UID5"


def web(url, ua=N.UA):
    assert "trackmania.exchange" in url, url         # trackmania.io never without a contact
    if "getonlinerecords" in url:
        return json.dumps({"Results": [{"DisplayName": "wr", "RecordTime": 4500, "RecordId": "r1"}] if "mapId=9&" in url else []}).encode()
    if "/api/maps" in url:
        i = int(url.split("id=")[1].split("&")[0])
        return json.dumps({"Results": [{"MapId": i, "MapUid": f"UID{i}", "Name": "My: map" if i == 5 else f"Map {i}",
                                        "MapType": "TM_Race", "VehicleName": "CarSport"}] if i < 90 else []}).encode()
    if "/api/replays" in url:
        return json.dumps({"Results": [{"ReplayId": 1, "ReplayTime": 5000, "HasFile": True, "User": {"Name": "a/b"}}]}).encode()
    if "/getonlinerecord/r1" in url:
        return ghost(4490, [(0, 1, 0)])             # improved since the list was copied
    return b"GBX map UID" + url.split("/mapgbx/")[1].encode() if "/mapgbx/" in url else G


def go(ms, ids="5", start=None):
    if start is not None:
        C.CONFIG_PATH.write_text(json.dumps(start), encoding="utf-8")
    N.get, N.replay_ms = web, lambda *a: ms
    N.setup(ids, ask=lambda q: "")
    return json.loads(C.CONFIG_PATH.read_text(encoding="utf-8"))


names = lambda c: [Path(e["map"]).name for e in c["map_pool"]]
c = go(5000, start=START)
assert (c["run"], c["pb_seconds"], c["max_lap_seconds"], c["envs"]) == ("My_ map", 5.0, 8, 3), c
assert (c["run_type"], c["algo"], c["base_name"], names(c)) == ("base", "iqn", "universal", ["My_ map.Map.Gbx"]), c
assert Path(c["map"]).read_bytes() == MAP and Path(c["pb_file"]).read_text().startswith("0 seed 77")
assert c["map_pool"] == [{k: c[k] for k in ("map", "pb_file", "pb_seconds")}]
c = go(5000, "6, https://trackmania.exchange/mapshow/7 5 99 abc")          # several; the ones that don't work are skipped
assert names(c) == ["My_ map.Map.Gbx", "Map 6.Map.Gbx", "Map 7.Map.Gbx"], c
assert C.coerce(c)["map_pool"] == c["map_pool"]
real, N.world_record = N.world_record, lambda uid, ask: ("wr", 4000, lambda: ghost(4000, [(0, 1, 0)]))
known, C.map_uid_for = C.map_uid_for, lambda f: "UID5" if "My_" in f else ""
assert go(4001, "5")["map_pool"] == c["map_pool"]    # a world record TICK can't replay: the old record stays
old, c = c, go(4000, "5")                            # a faster world record replaces the old one, same map file
assert [e["pb_seconds"] for e in c["map_pool"]] == [4.0, 5.0, 5.0] and "wr_4.000" in c["map_pool"][0]["pb_file"], c
assert [e["map"] for e in c["map_pool"]] == [e["map"] for e in old["map_pool"]], c
N.world_record, C.map_uid_for = real, known
assert names(go(5000, "")) == names(c)               # only Enter: the maps that are there already
keep = C.CONFIG_PATH.read_bytes()                    # no contact given: the leaderboard copy on Trackmania Exchange
c9 = go(4490, "9")["map_pool"][-1]
assert c9["pb_file"].endswith("Map 9_wr_4.490_inputs.txt") and c9["pb_seconds"] == 4.49, c9
C.CONFIG_PATH.write_bytes(keep)
before = C.CONFIG_PATH.read_bytes()
for bad in ("99", "abc"):
    try:
        go(5000, bad)
        raise SystemExit(f"accepted {bad!r}")
    except N.Stop:
        assert C.CONFIG_PATH.read_bytes() == before
for wrong in (5010, None):                           # TICK drives another time: never used as the record
    c = go(wrong, start=START)
    assert c["pb_file"] == "" and c["pb_seconds"] == 0, c
try:
    go(5000, "", start=START)
    raise SystemExit("accepted nothing")
except N.Stop:
    pass
assert START in [json.loads(f.read_text()) for f in (tmp / "old").glob("*.json")]
Path(c["map"]).write_bytes(b"another map")           # a different file of that name is kept
assert go(5000, start=START)["map"].endswith("My_ map (2).Map.Gbx") and Path(c["map"]).read_bytes() == b"another map"

# the maps trained on before are in the list from the first time on, each with its fastest record
(tmp / "slow.txt").write_text("0 accel 1"), (tmp / "fast.txt").write_text("0 accel 1")
for run, uid, pb, sec, mp, ms in (("A1", "UIDA", "slow.txt", 4.5, "a.Map.Gbx", 0), ("A2", "UIDA", "fast.txt", 0, "a.Map.Gbx", 4100),
                                  ("B", "UIDB", "gone.txt", 3, "b.Map.Gbx", 3000), ("C", "UID8", "slow.txt", 7, "c.Map.Gbx", 7047)):
    rd = tmp / "runs" / run
    rd.mkdir()
    (tmp / mp).write_bytes(b"map")
    (rd / "map_info.json").write_text(json.dumps({"uid": uid}))
    (rd / "pb_trace.json").write_text(json.dumps({"ms": ms or 1000, "file": str(tmp / pb) if ms else "another"}))
    (rd / "events.jsonl").write_text(json.dumps({"k": "start", "cfg": {"map": str(tmp / mp), "pb_file": str(tmp / pb),
                                                                        "pb_seconds": sec}}) + "\n")
c = go(5000, "8 5", start=START)                     # map 8 is one of them: not downloaded again
assert sorted(names(c)) == ["My_ map (2).Map.Gbx", "a.Map.Gbx", "c.Map.Gbx"], c
assert next(e for e in c["map_pool"] if e["map"].endswith("a.Map.Gbx"))["pb_seconds"] == 4.1, c
assert next(e for e in c["map_pool"] if e["map"].endswith("c.Map.Gbx"))["pb_seconds"] == 7.047, c   # not Settings' 7
assert c["max_lap_seconds"] == 11, c
(tmp / "runs" / "My_map").mkdir()
assert go(5000, start=START)["run"] == "My_ map_2"   # Run type "One map" would never continue another run by accident

(rd / "status.json").write_text(json.dumps({"state": "running", "heartbeat": time.time()}))
try:
    go(5000, start=START)
    raise SystemExit("changed the settings during training")
except N.Stop:
    assert json.loads(C.CONFIG_PATH.read_text()) == START
print("ALL PASSED")
