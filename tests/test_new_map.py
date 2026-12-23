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


def pack(ticks):
    """Per 10 ms tick (steer, gas, brake) or None = unchanged; the first tick says "vehicle"."""
    bits = []
    put = lambda v, n: bits.extend(v >> k & 1 for k in range(n))
    for i, t in enumerate(ticks):
        put(*((0, 1) if i == 0 else (1, 1)))
        if i == 0:
            put(0, 1), put(2, 34)
        put(1, 1)                                    # mouse unchanged
        put(int(t is None), 1)
        if t:
            put(t[0] & 255, 8), put(t[1], 1), put(t[2], 1)
    return sum(b << k for k, b in enumerate(bits)).to_bytes((len(bits) + 7) // 8, "little")


def ghost(ms, ticks):
    d = pack(ticks)
    block = lambda cid, x: struct.pack("<I", cid) + b"PIKS" + struct.pack("<I", len(x)) + x
    body = (block(0x03092005, struct.pack("<i", ms))
            + block(0x0309201D, struct.pack("<IIIiiII", 4, 1, 12, 0, -20, len(ticks), len(d)) + d)
            + block(0x03092025, struct.pack("<III", 1, 77, 0)))
    return b"GBX" + struct.pack("<H", 6) + b"BUUR" + struct.pack("<IIII", 0x03092000, 0, 1, 0) + body


G = ghost(5000, [(0, 1, 0), None, (-127, 1, 0), None, (127, 0, 1)])
assert N.ghosts(G) == [(5000, "0 seed 77\n-20 accel 1\n0 steer -127\n20 accel 0\n20 brake 1\n20 steer 127\n")]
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
MAP = b"GBX map UID1"


def web(url, ua=N.UA):
    assert "trackmania.exchange" in url, url         # trackmania.io never without a contact
    if "/api/maps" in url:
        return json.dumps({"Results": [{"MapId": 5, "MapUid": "UID1", "Name": "My: map", "MapType": "TM_Race",
                                        "VehicleName": "CarSport"}]}).encode()
    if "/api/replays" in url:
        return json.dumps({"Results": [{"ReplayId": 1, "ReplayTime": 5000, "HasFile": True, "User": {"Name": "a/b"}}]}).encode()
    return MAP if "/mapgbx/5" in url else G


def go(ms, answer=""):
    C.CONFIG_PATH.write_text(json.dumps(START), encoding="utf-8")
    N.get, N.replay_ms = web, lambda *a: ms
    N.setup("5", ask=lambda q: answer if "Number" in q else "")
    return json.loads(C.CONFIG_PATH.read_text(encoding="utf-8"))


c = go(5000)
assert (c["run"], c["pb_seconds"], c["max_lap_seconds"], c["envs"]) == ("My_ map", 5.0, 8, 3), c
assert Path(c["map"]).read_bytes() == MAP and Path(c["pb_file"]).read_text().startswith("0 seed 77")
for wrong in (5010, None):                           # TICK drives another time: never used as the record
    c = go(wrong)
    assert c["pb_file"] == "" and c["pb_seconds"] == 0, c
assert [json.loads(f.read_text()) for f in (tmp / "old").glob("*.json")][0] == START   # same second = one backup
Path(c["map"]).write_bytes(b"another map")           # a different file of that name is kept
assert go(5000)["map"].endswith("My_ map (2).Map.Gbx") and Path(c["map"]).read_bytes() == b"another map"

rd = tmp / "runs" / "R1"                             # continuing a run keeps the map + record it was trained with
rd.mkdir()
(rd / "latest.pt").write_bytes(b"x")
(rd / "map_info.json").write_text(json.dumps({"uid": "UID1"}))
(rd / "events.jsonl").write_text(json.dumps({"k": "start", "cfg": {"map": c["map"], "pb_file": "p.txt", "pb_seconds": 4.5}}) + "\n")
c = go(5000, "1")
assert (c["run"], c["pb_file"], c["pb_seconds"]) == ("R1", "p.txt", 4.5), c

assert c["iqn_warm_run"] == ""
START["algo"] = "iqn"                                # a new run can start from a trained IQN run
(rd / "champion.pt").write_bytes(b"x")
C.CONFIG_PATH.write_text(json.dumps(START), encoding="utf-8")
N.setup("5", ask=lambda q: "1" if "Start from" in q else "")
c = json.loads(C.CONFIG_PATH.read_text(encoding="utf-8"))
assert c["iqn_warm_run"] == "R1" and c["run"] != "R1", c
assert go(5000)["iqn_warm_run"] == ""

(rd / "status.json").write_text(json.dumps({"state": "running", "heartbeat": time.time()}))
try:
    go(5000)
    raise SystemExit("changed the settings during training")
except N.Stop:
    assert json.loads(C.CONFIG_PATH.read_text()) == START
print("ALL PASSED")
