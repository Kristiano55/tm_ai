"""Fixes of the 2026-12-21 code review: damaged / BOM config.json, dashboard (foreign websites, Stop after the run name
changed, laps read by two threads, what a new run on a trained map would start from), search laps don't open champion tests, start points rebuilt after a TICK hiccup.
Usage: python tests/test_review_fixes.py   (a few seconds)"""
import json, os, shutil, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="tmai_review_"))
for f in list(REPO.glob("*.py")) + [REPO / "dashboard.html"]:
    shutil.copy(f, TMP)
os.chdir(TMP)
sys.path[:0] = [str(REPO / "tests"), str(TMP)]
CFG = TMP / "config.json"
CFG.write_text(json.dumps({"map": "x", "run": "a", "envs": 1}))

import config as cfgmod  # noqa: E402
import dashboard as D  # noqa: E402
import tm_ai as T  # noqa: E402

FAILS = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f" ({extra})"))
    if not ok:
        FAILS.append(name)


def config_file():
    CFG.write_text('{"map": "M", "run": "bom", "w_progress": 0.07}', encoding="utf-8-sig")
    check("BOM config.json is read", cfgmod.load()["run"] == "bom" and T.read_json(CFG).get("w_progress") == 0.07)
    broken = '{"map": "M", "run": "Sapphire_A", "disc'
    CFG.write_text(broken)
    cfgmod.save(cfgmod.load())
    check("damaged config.json: warned + kept", cfgmod.DAMAGED in cfgmod.RUN_WARNINGS
          and (TMP / "config.damaged.json").read_text() == broken)


def dash():
    srv = D.ThreadingHTTPServer(("127.0.0.1", 0), D.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    me = f"127.0.0.1:{srv.server_port}"

    def req(path, body=None, **h):
        try:
            return urllib.request.urlopen(urllib.request.Request(f"http://{me}{path}", data=body, headers=h)).status
        except urllib.error.HTTPError as e:
            return e.code
    check("own page may save", req("/api/config", b'{"run": "trainA", "map": "x"}', Origin="http://" + me) == 200)
    check("another website may not", req("/api/config", b'{"run": "bad"}', Origin="https://evil.example") == 403
          and req("/api/config", b'{"run": "bad"}', Origin="null") == 403 and cfgmod.load()["run"] == "trainA")
    check("foreign Host gets no state", req("/api/state", Host="evil.example") == 403 and req("/api/state") == 200)
    popen = subprocess.Popen
    D.subprocess.Popen = lambda *a, **k: popen([sys.executable, "-c", "import time; time.sleep(60)"])
    D.start("train")
    D.subprocess.Popen = popen
    req("/api/config", b'{"run": "other"}')
    timer, D.threading.Timer = D.threading.Timer, lambda *a, **k: threading.Thread(target=lambda: None)
    req("/api/stop", b"{}")
    D.threading.Timer = timer
    check("Stop reaches the run that trains", (TMP / "runs/trainA/STOP").exists() and not (TMP / "runs/other/STOP").exists())
    D.PROC["p"].kill()
    D.PROC["p"].wait()
    (TMP / "runs/old").mkdir()
    (TMP / "runs/old/latest.pt").touch()
    (TMP / "runs/old/map_info.json").write_text('{"path": "x"}')
    for algo, ai in (("iqn", "universal_2"), ("iqn", ""), ("ppo", "universal_2")):
        CFG.write_text(json.dumps({"map": "x", "run": "fresh", "algo": algo, "iqn_warm_run": ai}))
        warm = ai if algo == "iqn" else ""
        try:
            urllib.request.urlopen(urllib.request.Request(f"http://{me}/api/start", data=b"{}"))
            check("Start asks first", False)
        except urllib.error.HTTPError as e:
            j = json.loads(e.read())
            check(f"Start asks first and says from which AI ({algo}, '{ai}')", e.code == 409 and j["warm"] == warm
                  and [r["name"] for r in j["choice"]] == ["old"], j)
        p = subprocess.run([sys.executable, "tm_ai.py", "train"], capture_output=True, text=True, encoding="utf-8",
                           env=dict(os.environ, PYTHONPATH=str(REPO / "tests"), PYTHONIOENCODING="utf-8"))
        check("so does the command line", p.returncode == 2 and ("what 'universal_2' learned" in p.stdout) == bool(warm)
              and ("start fresh" in p.stdout) != bool(warm), p.stdout + p.stderr)
    srv.shutdown()


def laps():
    f = TMP / "runs" / "race" / "events.jsonl"
    f.parent.mkdir(parents=True)
    f.write_text("".join(json.dumps({"k": "lap", "ms": None, "mid": 0, "t": i}) + "\n" for i in range(20000)))
    bad = []
    for _ in range(5):
        s = D.Store()
        th = [threading.Thread(target=s.refresh, args=(f,)) for _ in range(3)]
        [x.start() for x in th]
        [x.join() for x in th]
        bad += [s.n_all] if s.n_all != 20000 else []
    check("laps counted once with 3 readers", not bad, bad)
    for search, want in ((1, False), (0, True)):
        f.write_text(json.dumps({"k": "lap", "ms": 13000, "mid": 0, **({"search": 1} if search else {})}) + "\n")
        s = D.Store()
        s.refresh(f)
        check(f"champion tests open: search={search} -> {want}", T.full_lap_done(f.parent) == s.full == want)


def hiccup():
    (TMP / "pb.txt").write_text("0 accel 1\n")
    cfg = cfgmod.coerce(dict(cfgmod.DEFAULTS, map="x", run="h", envs=1, algo="iqn", pb_file=str(TMP / "pb.txt")))
    rd = cfgmod.run_dir(cfg)
    T.prepare_guide(cfg, rd)
    env = T.TMEnv(cfg, rd)
    G, snap, n = type(env.g), type(env.g).snapshot, [0]

    def once(s):
        n[0] += 1
        if n[0] == 3:
            raise T.TransportError("timed out")
        return snap(s)
    G.snapshot, g0 = once, env.g
    env.reset()
    check("hiccup while building: reconnected, no start points", env.g is not g0 and not env.starts)
    env.reset()
    check("built on the next lap", len(env.starts) > 2, len(env.starts))
    G.snapshot = snap
    env.close()


if __name__ == "__main__":
    config_file()
    dash()
    laps()
    hiccup()
    print("ALL PASSED" if not FAILS else f"FAILED: {FAILS}")
    os.chdir(REPO)
    shutil.rmtree(TMP, ignore_errors=True)
    os._exit(1 if FAILS else 0)
