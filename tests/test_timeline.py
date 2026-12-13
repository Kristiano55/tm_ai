"""Run timeline (timeline.py): buckets, medians, resume segments, marks, cfg diff, CLI.
Usage: python tests/test_timeline.py   (prints PASS / FAIL lines, exit 1 on failure; no game, no torch)"""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO)]

import timeline  # noqa: E402

FAILS = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f" ({extra})" if extra and not ok else ""))
    if not ok:
        FAILS.append(name)


def write_run(root, name, cfg2_buffer, greedy=True):
    d = root / name
    d.mkdir(parents=True)
    T0, T1 = 1_000_000.0, 2_000_000.0
    base = {"map": "C:\\Maps\\caelid ft.Map.Gbx", "run": name, "envs": 7, "discord_webhook": "***", "_x": 1,
            "iqn_buffer": 300000}
    ev = [{"k": "start", "cfg": dict(base), "t": T0}]
    # segment 1, bucket 0 (0..20 min): no-random laps 45, 46, 47 + one unfinished; mid-start + normal laps ignored
    for i, ms in enumerate([45000, 46000, 47000, None]):
        ev.append({"k": "lap", "ms": ms, "mid": 0, "greedy": 1 if greedy else 0, "t": T0 + 60 + i})
    ev.append({"k": "lap", "ms": 30000, "mid": 1, "greedy": 1, "t": T0 + 70})       # mid-track start: skipped
    if greedy:
        ev.append({"k": "lap", "ms": 50000, "mid": 0, "greedy": 0, "t": T0 + 71})   # random lap: not no-random
    ev.append({"k": "rb", "t": T0 + 72, "x": 1})
    ev.append({"k": "test", "ms": 46500, "promoted": True, "t": T0 + 100})
    ev.append({"k": "test", "ms": None, "promoted": False, "t": T0 + 110})
    ev.append({"k": "upd", "steps": 500000, "v": 2.0, "vl": 0.5, "t": T0 + 200})
    ev.append({"k": "upd", "steps": 900000, "v": 4.0, "vl": 0.3, "t": T0 + 1100})
    # segment 1, bucket 1 (20..40 min): kick
    ev.append({"k": "lap", "ms": 44000, "mid": 0, "greedy": 1 if greedy else 0, "t": T0 + 1300})
    ev.append({"k": "kick", "t": T0 + 1310})
    # resume: segment 2 with a changed setting
    c2 = dict(base, iqn_buffer=cfg2_buffer)
    ev.append({"k": "start", "cfg": c2, "t": T1})
    for i, ms in enumerate([44500, 44700]):
        ev.append({"k": "lap", "ms": ms, "mid": 0, "greedy": 1 if greedy else 0, "t": T1 + 30 + i})
    ev.append({"k": "upd", "steps": 1500000, "v": 6.0, "vl": 0.2, "t": T1 + 40})
    with open(d / "events.jsonl", "w", encoding="utf-8") as f:
        for e in ev:
            f.write(json.dumps(e) + "\n")
        f.write("{broken line\n")
    (d / "best.json").write_text(json.dumps({"champion_ms": 44000}), encoding="utf-8")
    hms = lambda t: time.strftime("%H:%M:%S", time.localtime(t))                      # noqa: E731
    (d / "train.log").write_text(f"{hms(T0 + 5)} start\n{hms(T0 + 1400)} IQN: learning blew up (loss 0.4 -> 2.5)\n",
                                 encoding="utf-8")
    return d


def main():
    root = Path(tempfile.mkdtemp())
    a = write_run(root, "run_a", 100000)
    write_run(root, "run_b", 300000, greedy=False)
    b = (root / "run_b" / "best.json")
    b.write_text(json.dumps({"champion_ms": 43000}), encoding="utf-8")
    ra = timeline.load_run(a, 1200)
    check("two resume segments", len(ra["segs"]) == 2, len(ra["segs"]))
    rs = timeline.rows(ra, 1200)
    r0 = rs[0]
    check("bucket 0 no-random finished/total 3/4", (r0["fin"], r0["tot"]) == (3, 4), (r0["fin"], r0["tot"]))
    check("bucket 0 median 46 / best 45", r0["med"] == 46.0 and r0["best"] == 45.0, (r0["med"], r0["best"]))
    check("bucket 0 p10", abs(r0["p10"] - 45.2) < 1e-9, r0["p10"])
    check("bucket 0 tests best 46.5, promoted C", r0["tbest"] == 46.5 and r0["marks"] == "C", (r0["tbest"], r0["marks"]))
    check("bucket 0 v / vl means, steps at end", (r0["v"], round(r0["vl"], 3), r0["steps"]) == (3.0, 0.4, 900000),
          (r0["v"], r0["vl"], r0["steps"]))
    check("bucket 1 kick K + blow-up B from train.log", rs[1]["marks"] == "KB" and rs[1]["med"] == 44.0, rs[1])
    check("segment 2 bucket", rs[2]["seg"] == 1 and rs[2]["fin"] == 2 and abs(rs[2]["med"] - 44.6) < 1e-9, rs[2])
    check("cum time continues over segments", rs[2]["cum0"] == rs[1]["cum1"], (rs[1]["cum1"], rs[2]["cum0"]))
    rb = timeline.rows(timeline.load_run(root / "run_b", 1200), 1200)
    check("PPO-style run: all full laps from the spawn", (rb[0]["fin"], rb[0]["tot"]) == (3, 4), rb[0])
    d = timeline.cfg_diff([ra["segs"][0]["cfg"], timeline.load_run(root / "run_b")["segs"][0]["cfg"]])
    check("cfg diff: run name / webhook / _ keys ignored", d == {}, d)
    d2 = timeline.cfg_diff([ra["segs"][1]["cfg"], timeline.load_run(root / "run_b")["segs"][1]["cfg"]])
    check("cfg diff between runs", d2 == {"iqn_buffer": ["100000", "300000"]}, d2)
    text = timeline.write_report(["run_a", "run_b", "nope"], 20, root)
    check("report header + champion", "=== run_a" in text and "44.000 s" in text and "43.000 s" in text)
    check("resume note shows the changed setting", "iqn_buffer 300000 -> 100000" in text, text)
    check("missing run reported", "nope: no events.jsonl (run folder not found)" in text)
    check("comparison lines", "Comparison" in text and "best 20-min median" in text)
    check("_timeline.txt written", (root / "_timeline.txt").read_text(encoding="utf-8") == text)
    p = subprocess.run([sys.executable, str(REPO / "tm_ai.py"), "timeline", "run_a", "--every", "10",
                        "--runs-dir", str(root)], capture_output=True, text=True, cwd=str(root))
    check("CLI runs", p.returncode == 0 and "one row per 10 min" in p.stdout, (p.returncode, p.stderr[-500:]))
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
