"""Add maps to the one AI that learns every map: paste Trackmania Exchange (TMX) map IDs, and this downloads each map and
its record, turns the record's inputs into a TICK input file (checked by replaying it) and fills them in in config.json.
Start: new_map.bat. The record is only used like any PB file (target line, ghost, practice starts), never imitated."""
import json
import math
import re
import socket
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import config as C

TMX, TMIO = "https://trackmania.exchange", "https://trackmania.io"
UA = "map-fetcher/1.0"
CONTACT = C.ROOT / "runs" / "_tmio_contact.txt"     # git-ignored; typed by the user, trackmania.io requires one
RACE_TYPE = "TM_Race"


class Stop(Exception):
    """A plain message for the user; nothing was changed in config.json."""


# --- ghost / replay files (GBX) ---------------------------------------------------------------------------------
def lzo_unpack(s, size):
    """LZO1X, the compression inside GBX files."""
    o, i, lits = bytearray(), 0, 0

    def more(n):                                    # long lengths: zero bytes count 255 each
        nonlocal i
        while s[i] == 0:
            n, i = n + 255, i + 1
        i += 1
        return n + s[i - 1]

    if s[0] > 17:
        n, i = s[0] - 17, 1
        o += s[i:i + n]
        i, lits = i + n, min(n, 4)
    while True:
        b, i = s[i], i + 1
        if b < 16 and lits == 0:                    # a run of plain bytes
            n = (b or more(15)) + 3
            o += s[i:i + n]
            i, lits = i + n, 4
            continue
        low = b & 3
        if b < 16:
            n, back = (3, 2049) if lits == 4 else (2, 1)
            back, i = back + (s[i] << 2) + (b >> 2), i + 1
        elif b < 64:
            k = 7 if b < 32 else 31
            n = ((b & k) or more(k)) + 2
            w, i = s[i] | s[i + 1] << 8, i + 2
            low, back = w & 3, (w >> 2) + (16384 + ((b & 8) << 11) if b < 32 else 1)
            if b < 32 and back == 16384:            # end mark
                break
        else:
            n = 3 + ((b >> 5) & 1) if b < 128 else 5 + ((b >> 5) & 3)
            back, i = (s[i] << 3) + ((b >> 2) & 7) + 1, i + 1
        p = len(o) - back
        if p < 0 or len(o) > size:
            raise ValueError("damaged file")
        o += (o[p:p + n] * (n // back + 1))[:n]     # a copy may overlap itself
        o += s[i:i + low]
        i, lits = i + low, low
    if len(o) != size:
        raise ValueError("damaged file")
    return bytes(o)


def gbx_body(b):
    if b[:3] != b"GBX" or b[5:7] != b"BU":
        raise ValueError("not a GBX file")
    p = 17 + struct.unpack_from("<I", b, 13)[0]
    if struct.unpack_from("<I", b, p + 4)[0]:
        raise ValueError("GBX file with outside references")
    p += 8
    if b[7:8] == b"U":
        return b[p:]
    size, packed = struct.unpack_from("<II", b, p)
    return lzo_unpack(b[p + 8:p + 8 + packed], size)


def ghosts(data):
    """[(race time ms, TICK input text)] of every TM2020 ghost in a .Ghost.Gbx / .Replay.Gbx."""
    body = gbx_body(data)

    def blocks(cid):
        # shortcut: finds a ghost's blocks by their marker instead of reading the whole file structure
        k, j = struct.pack("<I", cid) + b"PIKS", -1
        while (j := body.find(k, j + 1)) >= 0:
            yield j, body[j + 12:j + 12 + struct.unpack_from("<I", body, j + 8)[0]]
    times, seeds, out = list(blocks(0x03092005)), list(blocks(0x03092025)), []
    for j, d in blocks(0x0309201D):                 # the inputs
        ms = [struct.unpack("<i", x)[0] for k, x in times if k < j]
        seed = [struct.unpack_from("<I", x, len(x) - 8)[0] for k, x in seeds if k > j]
        if struct.unpack_from("<I", d)[0] != 4 or not struct.unpack_from("<I", d, 4)[0] or not ms or ms[-1] <= 0:
            continue
        out.append((ms[-1], inputs_text(d[8:], seed[0] if seed else 0)))
    return out


def inputs_text(d, seed):
    """One player's inputs, packed bit by bit per 10 ms tick -> TICK input text."""
    ver, _, offset, ticks, size = struct.unpack_from("<IiiII", d)
    if ver != 12:
        raise ValueError(f"inputs of an unknown game version ({ver})")
    bits, end, pos = int.from_bytes(d[20:20 + size], "little"), size * 8, 0

    def read(n):
        nonlocal pos
        if pos + n > end:
            raise EOFError
        pos += n
        return bits >> (pos - n) & (1 << n) - 1
    out, kind, was = [f"0 seed {seed}"], 0, {"steer": "0", "accel": 0, "brake": 0}
    st, key, s, a, b = 0, 5, 0, 0, 0                # key: action key 1-5 = at most 20-100 % steering (5 = none)
    try:
        for i in range(ticks):
            ms = i * 10 + offset
            if not read(1):                         # buttons changed
                if read(1):
                    read(2)                         # only the horn
                else:
                    st, old = read(34), st
                    kind = st & 15
                    for k in range(1, 6):           # a new press; the same key again switches it off
                        if (st & ~old) >> (13 + 2 * k) & 1:
                            key = 5 if k == key else k
                    if kind in (12, 13):
                        raise ValueError("steering finer than TICK's steps")
                    out += [f"{ms} {k}" for bit, k in ((31, "respawn"), (33, "srespawn")) if st >> bit & 1]
            if not read(1):
                read(32)                            # mouse
            if kind and not read(1):
                if kind not in (2, 3, 4):           # on foot
                    read(8)
                    continue
                s, a, b = read(8), read(1), read(1)
                s -= 256 * (s > 127)
            # a changed limit counts at once, also while a steering key is held; TICK reads "steer 0.4" as 40 %
            for k, v in (("accel", a), ("brake", b), ("steer", f"{s / 127 * key / 5:.6f}" if s and key < 5 else str(s))):
                if v != was[k]:
                    was[k] = v
                    out.append(f"{ms} {k} {v}")
    except EOFError:                                # the game leaves the last unchanged ticks out
        pass
    return "\n".join(out) + "\n"


# --- web --------------------------------------------------------------------------------------------------------
def get(url, ua=UA):
    time.sleep(0.5)                                 # be gentle with these free sites
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": ua}), timeout=60) as r:
            return r.read(200_000_000)
    except (urllib.error.URLError, OSError) as e:
        raise ConnectionError(f"{url.split('/')[2]}: {e}") from e


def map_id(text):
    m = re.fullmatch(r"\s*(?:\S*trackmania\.exchange/\S*?/)?(\d{1,9})(?:[/?#]\S*)?\s*", text)
    if not m:
        raise Stop("That is not a map ID. Example: 78349, or https://trackmania.exchange/mapshow/78349")
    return int(m[1])


def map_info(mid):
    r = json.loads(get(f"{TMX}/api/maps?id={mid}&fields=MapId,MapUid,Name,MapType,VehicleName"))["Results"]
    if not r:
        raise Stop(f"Trackmania Exchange has no map with ID {mid}.")
    if r[0].get("MapType") != RACE_TYPE:
        raise Stop(f"'{r[0]['Name']}' is not a race map ({r[0].get('MapType')}); the AI can only train on race maps.")
    return r[0]


def world_record(m, ask):
    """(name, ms, download) of the online world record, None when not available: from trackmania.io, or without a contact
    from the leaderboard copy on Trackmania Exchange (a few days old at times)."""
    who = CONTACT.read_text(encoding="utf-8").strip() if CONTACT.exists() else ""
    if not who:
        print("\nThe newest world record is on trackmania.io. That site requires a contact with every request, so it can\n"
              "reach you if something goes wrong. What you type is sent to trackmania.io only, and kept in\n"
              f"{CONTACT}")
        who = ask("Your Discord name (Enter = skip, use Trackmania Exchange's copy of the leaderboard): ").strip()
        who = "".join(c for c in who if 32 <= ord(c) < 127)[:80]
        if who:
            CONTACT.parent.mkdir(exist_ok=True)
            CONTACT.write_text(who, encoding="utf-8")
    ua = f"tm_ai new_map (downloads the record ghost of one map to train an AI on it; contact: {who})"
    try:
        if who:
            top = (json.loads(get(f"{TMIO}/api/leaderboard/map/{m['MapUid']}?offset=0&length=1", ua)).get("tops") or [None])[0]
            if top and str(top.get("url", "")).startswith("/api/"):
                return top["player"]["name"], int(top["time"]), lambda: get(TMIO + top["url"], ua)
    except (ConnectionError, ValueError, KeyError, TypeError) as e:
        print(f"Could not get the world record from trackmania.io ({str(e)[:120]}).")
    try:
        r = json.loads(get(f"{TMX}/api/maps/getonlinerecords?mapId={m['MapId']}&count=1&fields="))["Results"]
        if r:
            return r[0]["DisplayName"], int(r[0]["RecordTime"]), lambda: get(f"{TMX}/getonlinerecord/{r[0]['RecordId']}")
        print("No online record found for this map.")
    except (ConnectionError, ValueError, KeyError, TypeError) as e:
        print(f"Could not get the online records from Trackmania Exchange ({str(e)[:120]}).")
    return None


def tmx_replays(mid):
    r = json.loads(get(f"{TMX}/api/replays?mapId={mid}&fields=ReplayId,ReplayTime,User.Name,HasFile&count=20"))["Results"]
    r = sorted((x for x in r if x.get("HasFile") and x.get("ReplayTime", 0) > 0), key=lambda x: x["ReplayTime"])
    return [(x["User"]["Name"], x["ReplayTime"], lambda i=x["ReplayId"]: get(f"{TMX}/recordgbx/{i}")) for x in r[:3]]


# --- files + settings -------------------------------------------------------------------------------------------
def safe(name):
    return re.sub(r"\s+", " ", "".join(c if c.isalnum() or c in " -_.'()" else "_" for c in name)).strip(" .")[:60] or "map"


def put(folder, name, ext, data):
    """Write a file without ever replacing a different one (then: name (2), name (3), ...)."""
    folder.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        f = folder / f"{name}{f' ({n})' if n > 1 else ''}{ext}"
        if not f.exists():
            f.write_bytes(data)
            return f
        if f.read_bytes() == data:
            return f
        n += 1


def no_training():
    for f in (C.ROOT / "runs").glob("**/status.json"):
        st = C._read(f)
        if st.get("state") == "running" and time.time() - st.get("heartbeat", 0) < 150:
            raise Stop(f"Training is running ({f.parent.name}). Stop it first, then start this again.")


def replay_ms(cfg, map_file, inputs):
    """The time these inputs drive in TICK on this map (None = no finish)."""
    import tm_ai as T
    T.ensure_tick_services()
    env = T.TMEnv(dict(cfg, map=str(map_file), pb_file=""), None, shorten=False, role="record check")
    try:
        return T.trace_record(env.g, T.InputText.read(str(inputs)), ticks=cfg["ticks_per_step"])[1]
    finally:
        env.close()


def trained_maps():
    """{map UID: pool entry} of every map a run was trained on, if its map and record files are still there. More than
    one record for a map: the fastest."""
    out = {}
    for r in C.list_runs():
        d, cfg = C.ROOT / "runs" / r["name"], {}
        if not r["uid"] or not (d / "events.jsonl").exists():
            continue
        for line in open(d / "events.jsonl", encoding="utf-8", errors="replace"):
            if '"start"' in line:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                cfg = e.get("cfg") or cfg if e.get("k") == "start" else cfg
        pb, tr = cfg.get("pb_file") or "", C._read(d / "pb_trace.json")
        ms = tr.get("ms") if pb and tr.get("file") == str(Path(pb)) else None      # exact; Settings often hold 44.1 for 44.047
        e = {"map": cfg.get("map") or "", "pb_file": pb, "pb_seconds": ms / 1000 if ms else cfg.get("pb_seconds") or 0}
        if (e["pb_seconds"] and Path(e["map"]).is_file() and Path(e["pb_file"]).is_file()
                and e["pb_seconds"] < out.get(r["uid"], e | {"pb_seconds": 1e9})["pb_seconds"]):
            out[r["uid"]] = e
    return out


def write_config(new):
    no_training()
    cfg = C._read_config() if C.CONFIG_PATH.exists() else {}
    if cfg is None:
        raise Stop(f"{C.CONFIG_PATH.name} is damaged; open the dashboard and press Save first.")
    if C.CONFIG_PATH.exists():
        b = put(C.ROOT / "old", f"config.before_new_map_{time.strftime('%Y-%m-%d_%H%M%S')}", ".json",
                C.CONFIG_PATH.read_bytes())
        print(f"Old settings kept in {b}")
    cfg.update(new)
    tmp = C.CONFIG_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tmp.replace(C.CONFIG_PATH)


def fetch(cfg, m, wr):
    """Download a map + its record (wr: from world_record) -> pool entry {map, pb_file, pb_seconds}."""
    name, uid = safe(m["Name"]), m["MapUid"]
    data = get(f"{TMX}/mapgbx/{m['MapId']}")
    if data[:3] != b"GBX" or uid.encode() not in data[:20000]:
        raise Stop("The downloaded file is not this map.")
    folder = Path(cfg["maps_folder"] or Path.home() / "Documents" / "Trackmania" / "Maps")
    mf = put(folder, name, ".Map.Gbx", data)
    print(f"Saved {mf}")
    tries = [(*wr, "world record")] if wr else []
    try:
        tries += [(*r, "Trackmania Exchange replay") for r in tmx_replays(m["MapId"])]
    except (ConnectionError, ValueError, KeyError) as e:
        print(f"Could not list the replays on Trackmania Exchange ({str(e)[:120]}).")
    for who, ms, load, what in tries:
        try:
            # the list can be older than the ghost: a record holder who improved since then is even better
            ms, txt = min((g for g in ghosts(load()) if g[0] == ms or what == "world record" and g[0] < ms), default=(ms, None))
            if txt is None:
                raise ValueError(f"no ghost of {ms / 1000:.3f} s in the file")
            pf = put(folder, f"{name}_{safe(who)}_{ms / 1000:.3f}", "_inputs.txt", txt.encode())
            print(f"Replaying the {what} by {who} ({ms / 1000:.3f} s) in TICK ...")
            got = replay_ms(cfg, mf, pf)
        except Exception as e:                  # a bad record must not stop the map setup
            print(f"The {what} by {who} can't be used: {str(e)[:160]}")
            continue
        if got != ms:
            print(f"The {what} by {who} can't be used: TICK gets "
                  f"{f'{got / 1000:.3f} s' if got else 'no finish'} instead of {ms / 1000:.3f} s.")
            continue
        print(f"Exact match: {ms / 1000:.3f} s.")
        if wr and what != "world record":
            print(f"This is not the world record: {(ms - wr[1]) / 1000:.3f} s slower.")
        elif not wr:
            print("This is the best replay on Trackmania Exchange; the real world record may be faster.")
        return {"map": str(mf), "pb_file": str(pf), "pb_seconds": ms / 1000}
    print("No usable record: the map is added without one. The AI then has no target line there.")
    return {"map": str(mf), "pb_file": "", "pb_seconds": 0.0}


def setup(text, ask=input):
    """Add the maps (IDs or links, separated by spaces) to the one AI that learns every map; nothing else to choose."""
    no_training()
    cfg, old, last = C.load(), trained_maps(), None
    pool = {e["map"]: e for e in cfg["map_pool"] or old.values()}
    if pool and not cfg["map_pool"]:
        print(f"The {len(pool)} maps you already trained on, with a record, are in its list too.")
    if not text.strip() and pool:                    # only Enter: the maps that are there already
        last = next(iter(pool.values()))
        name = safe(Path(last["map"]).name.removesuffix(".Map.Gbx"))
    for t in re.split(r"[\s,;]+", text.strip()) if text.strip() or not pool else []:
        try:
            m = map_info(map_id(t))
            print(f"\nMap: {m['Name']}")
            if m.get("VehicleName") != "CarSport":
                print(f"Note: this map starts with the {m.get('VehicleName')}, the AI was only ever tried with the normal car.")
            e = next((e for e in pool.values() if e["pb_file"] and C.map_uid_for(e["map"]) == m["MapUid"]), None) \
                or old.get(m["MapUid"])
            if e:
                print(f"You already have this map with a record of {e['pb_seconds']:.3f} s.")
            wr = world_record(m, ask)
            if not e or wr and wr[1] < round(e["pb_seconds"] * 1000):
                new = fetch(cfg, m, wr)
                if not e:
                    e = new
                elif 0 < new["pb_seconds"] < e["pb_seconds"]:      # same map file: its folder and champion stay
                    e = {**new, "map": e["map"]}
            last = e
            pool[last["map"]], name = last, safe(m["Name"])
        except (Stop, ConnectionError) as e:
            print(f"{t}: {e}")
    if last is None:
        raise Stop("Nothing was changed.")
    n, run = 1, name                                 # for a run on this map alone (Run type: One map)
    while C.find_run(run):
        n += 1
        run = f"{name}_{n}"
    ai = cfg["base_name"] if cfg["run_type"] == "base" and cfg["algo"] == "iqn" else "universal"
    need = math.ceil(1.5 * max(e["pb_seconds"] for e in pool.values()))
    write_config({**last, "run": run, "run_type": "base", "algo": "iqn", "base_name": ai,
                  "map_pool": list(pool.values()), "max_lap_seconds": max(cfg["max_lap_seconds"], need)})
    print(f"\nReady to train: one AI ('{ai}') that learns these {len(pool)} maps together:")
    for e in pool.values():
        print(f"  {Path(e['map']).name.removesuffix('.Map.Gbx')}: "
              + (f"record {e['pb_seconds']:.3f} s" if e["pb_file"] else "no record"))
    print("A new map is first driven without any training on it, so you can see how well the AI copes with it.")
    with socket.socket() as s:
        s.settimeout(0.5)
        if s.connect_ex(("127.0.0.1", 8765)) == 0:
            print("\nThe dashboard is open: reload it (F5) before you press Save or Start, or it puts the old maps back.")
        else:
            print("\nOpen the dashboard (start_dashboard.bat) and press Start.")


def main():
    text = " ".join(sys.argv[1:]) or input("Trackmania Exchange map ID or link (several: put a space in between; "
                                           "only Enter: use the maps you already have): ")
    try:
        setup(text)
    except (Stop, ConnectionError) as e:
        print(f"\n{e}")
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")


if __name__ == "__main__":
    main()
