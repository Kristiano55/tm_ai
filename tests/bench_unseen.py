"""Real-game check, no training: how well do the saved states of an all-maps AI drive maps it never trained on, and since
when? Run with training stopped. Usage: python tests/bench_unseen.py <maps.json> <run folder> [<run folder> ...] [--every 2]
maps.json: [{"map": path, "pb_file": path}, ...]. A run folder has iqn.json + states/latest_XXXXM.pt; a state that is in two
folders is driven with the first one's iqn.json (the backup from before a switch goes first). Every state drives every map
like the transfer test does (no random actions + 2 seeds); each map is opened once. Table + runs/_unseen/result.json."""
import argparse
import json
import multiprocessing as mp
import shutil
import sys
import tempfile
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parent.parent)     # not tests/: the fake game lives there
import config as cfgmod  # noqa: E402
import iqn  # noqa: E402
import tm_ai as T  # noqa: E402


def one_map(job):
    entry, states = job
    iqn.torch.set_num_threads(1)
    cfg, env, out = cfgmod.load(), None, {}
    for name, (f, meta) in states.items():
        with tempfile.TemporaryDirectory() as d:              # load_driver wants a run folder
            shutil.copy(meta, Path(d) / "iqn.json")
            shutil.copy(f, Path(d) / "latest.pt")
            c0, net, steps = iqn.load_driver(cfg, d)
        if env is None:
            c = cfgmod.map_cfg(c0, dict(entry, pb_seconds=0), 0)
            rd = cfgmod.ROOT / "runs" / "_unseen" / c["_slug"]
            rd.mkdir(parents=True, exist_ok=True)
            T.prepare_guide(c, rd)
            iqn.NM[0] = int(c0.get("_iqn_modes") or 3)
            env = T.TMEnv(c, rd, shorten=False, role="unknown map")
        out[name] = []
        for sd in (None, 1000, 1001):
            inf = iqn.run_lap(env, net, c, sd, steps)
            length = env.dense[2][-1] if env.dense is not None else env.lap_len
            out[name].append(1.0 if inf["finished"] else min(float(env._s) / max(length, 1.0), 0.99))
        print(f"{Path(entry['map']).name[:30]} {name}: " + " ".join(f"{p:.0%}" for p in out[name]), flush=True)
    env.close()
    return entry["map"], out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("maps")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--every", type=int, default=2)
    a = ap.parse_args()
    states = {}
    for rd in map(Path, a.runs):
        for f in sorted((rd / "states").glob("latest_*M.pt")):
            if int(f.stem[7:-1]) % a.every == 0:
                states.setdefault(f.stem[7:], (str(f), str(rd / "iqn.json")))
    states = dict(sorted(states.items()))
    with mp.get_context("spawn").Pool(4) as pool:
        res = dict(pool.map(one_map, [(e, states) for e in json.loads(Path(a.maps).read_text(encoding="utf-8-sig"))], 1))
    print("\nstate   finished tries   mean share of the lap   share per map (mean of 3)")
    for s in states:
        t = [m[s] for m in res.values()]
        print(f"{s}  {sum(p == 1 for x in t for p in x):3d} of {3 * len(t)}   {sum(map(sum, t)) / 3 / len(t):6.0%}   "
              + " ".join(f"{sum(x) / 3:4.0%}" for x in t))
    T.write_json(cfgmod.ROOT / "runs" / "_unseen" / "result.json", res)
