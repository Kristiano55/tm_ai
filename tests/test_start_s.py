"""Lap events say where a lap started: `s0` = m along the line (0 = spawn). A fresh 1-min fake IQN run with a PB file
(mid-track starts along the PB right away) must log s0 > 0 for every mid-track lap and s0 == 0 for every spawn lap.
Usage: python tests/test_start_s.py   (about 1.5 minutes)"""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main():
    d = Path(tempfile.mkdtemp(prefix="tmai_start_s_"))
    for f in REPO.glob("*.py"):
        shutil.copy(f, d)
    (d / "pb.txt").write_text("0 accel 1\n")
    (d / "config.json").write_text(json.dumps({"map": "x", "run": "t", "envs": 2, "test_every_laps": 3,
                                               "time_limit_min": 1, "algo": "iqn", "pb_file": "pb.txt"}))
    env = dict(os.environ, PYTHONPATH=str(REPO / "tests"), TMAI_IQN_WARMUP="3000")
    subprocess.run([sys.executable, "-u", "tm_ai.py", "train", "--new"], cwd=d, env=env, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=300)
    ev = [json.loads(l) for l in open(d / "runs" / "t" / "events.jsonl")]
    laps = [e for e in ev if e["k"] == "lap"]
    mid = [e for e in laps if e.get("mid")]
    spawn = [e for e in laps if not e.get("mid")]
    shutil.rmtree(d, ignore_errors=True)
    bad_mid = [e.get("s0") for e in mid if not (e.get("s0") or 0) > 0]
    bad_spawn = [e.get("s0") for e in spawn if e.get("s0") != 0]
    ok = bool(mid) and bool(spawn) and not bad_mid and not bad_spawn
    print(f"{'PASS' if ok else 'FAIL'}: {len(mid)} mid-track laps (s0 {sorted({e.get('s0') for e in mid})[:8]}...), "
          f"{len(spawn)} spawn laps; bad mid {bad_mid[:5]}, bad spawn {bad_spawn[:5]}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
