"""Search while training, end to end on the fake tickgym (plan docs/plans/search_update.md C).
Usage: python tests/test_search_train.py [--corner]  -> PASS/FAIL per check, exit 1 on failure.
1-min IQN run, 3 cars, 1 search car: no crash, search lap events, the 5-min search line, the replay grows, the
other cars' laps are normal; an old run (iqn.json without "search") gets no search. --corner: TICKGYM_FAKE_CORNER=1
with gas+brake, prints how often the search car vs the normal cars hold gas+brake at z 400..460 (no assert)."""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OK = []


def check(name, cond, extra=""):
    OK.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + (f"  ({extra})" if extra else ""))


def run(extra_cfg, env_extra=None, minutes=1):
    tmp = Path(tempfile.mkdtemp(prefix="tc-search-"))
    for f in REPO.glob("*.py"):
        shutil.copy(f, tmp)
    cfg = {"map": "x", "run": "t", "envs": 3, "algo": "iqn", "iqn_search_cars": 1, "test_every_laps": 3,
           "time_limit_min": minutes, **extra_cfg}
    (tmp / "config.json").write_text(json.dumps(cfg))
    env = dict(os.environ, PYTHONPATH=str(REPO / "tests"), TMAI_IQN_WARMUP="3000", TMAI_PROF_S="20",
               **(env_extra or {}))
    p = subprocess.run([sys.executable, "-u", "tm_ai.py", "train"], cwd=tmp, env=env, capture_output=True,
                       text=True, timeout=600)
    ev = [json.loads(x) for x in (tmp / "runs/t/events.jsonl").read_text().splitlines() if x.strip()]
    return tmp, p, ev


def main():
    tmp, p, ev = run({})
    out = p.stdout + p.stderr
    laps = [e for e in ev if e.get("k") == "lap"]
    sl, nl = [e for e in laps if e.get("search")], [e for e in laps if not e.get("search")]
    check("no crash", p.returncode == 0 and "Traceback" not in out, out[-400:] if p.returncode else "")
    check("default lookahead 1.5 s", "every 0.5 s, looking 1.5 s ahead (search laps drive ~25x" in out)
    check("search lap events", len(sl) >= 1, f"{len(sl)} search laps")
    lines = [x for x in out.splitlines() if "search:" in x and "branches" in x]
    check("5-min search line", lines, lines[0].split("search:")[1].strip() if lines else "")
    ups = [e for e in ev if e.get("k") == "upd"]
    check("replay grows / learner learns", ups and ups[-1]["steps"] > 3000, f"steps {ups[-1]['steps'] if ups else 0}")
    fin = [e for e in nl if e.get("ms")]
    check("non-search laps normal", len(nl) > 10 and fin, f"{len(nl)} laps, {len(fin)} finished")
    check("iqn.json search", json.loads((tmp / "runs/t/iqn.json").read_text()).get("search") is True)
    # old run: iqn.json without "search" + a model -> no search cars
    sys.path[:0] = [str(REPO / "tests"), str(tmp)]
    os.chdir(tmp)
    import iqn
    meta = json.loads((tmp / "runs/t/iqn.json").read_text())
    meta.pop("search")
    (tmp / "runs/t/iqn.json").write_text(json.dumps(meta))
    import config as cfgmod
    c = iqn.layout_cfg(dict(cfgmod.load(), envs=3, iqn_search_cars=2), tmp / "runs/t", quiet=True)
    check("old run gets no search", c["_iqn_search"] == 0 and not c["_iqn_search_on"])
    c = iqn.layout_cfg(dict(cfgmod.load(), envs=3, iqn_search_cars=2, resume=False), tmp / "runs/t", quiet=True)
    check("new run: search cars capped at envs - 1", c["_iqn_search"] == 2)
    if "--corner" in sys.argv:
        corner()
    sys.exit(0 if all(OK) else 1)


def corner():
    tmp, p, ev = run({"iqn_gas_brake": True}, {"TICKGYM_FAKE_CORNER": "1"}, minutes=3)
    laps = [e for e in ev if e.get("k") == "lap"]
    third = laps[2 * len(laps) // 3:]
    for name, ls in (("search", [e for e in third if e.get("search")]), ("normal", [e for e in third if not e.get("search")])):
        gb = [(e.get("ast") or {}).get("m", [0, 0, 0, 0])[3:4] or [0] for e in ls]
        fin = sorted(e["ms"] for e in ls if e.get("ms") and not e.get("mid"))
        print(f"corner {name}: last third {len(ls)} laps, {len(fin)} finished from the spawn"
              + (f" (median {fin[len(fin) // 2] / 1000:.2f} s)" if fin else "")
              + f", mean gas+brake share {sum(g[0] for g in gb) / max(len(gb), 1):.3f}")


if __name__ == "__main__":
    main()
