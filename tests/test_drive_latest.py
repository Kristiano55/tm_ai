"""IQN `drive` without a champion: one greedy lap of latest.pt -> latest_play.txt (no play.txt / play_result.json);
with a champion it still replays champion_actions.json.
Usage: python tests/test_drive_latest.py   (~2 min, fake tickgym; PASS / FAIL lines, exit 1 on failure)"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FAILS = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f" ({extra})" if extra and not ok else ""))
    if not ok:
        FAILS.append(name)


def run(tmp, *args, timeout=400):
    env = dict(os.environ, PYTHONPATH=str(REPO / "tests"), TMAI_IQN_WARMUP="3000", PYTHONIOENCODING="utf-8")
    p = subprocess.run([sys.executable, "-u", "tm_ai.py", *args], cwd=tmp, env=env, capture_output=True,
                       text=True, encoding="utf-8", errors="replace", timeout=timeout)
    return p.stdout + p.stderr


def main():
    tmp = Path(tempfile.mkdtemp(prefix="tmai_drive_latest_"))
    for f in REPO.glob("*.py"):
        shutil.copy(f, tmp)
    (tmp / "config.json").write_text(json.dumps({"map": "x", "run": "t", "algo": "iqn", "envs": 2,
                                                 "test_every_laps": 3, "time_limit_min": 1}))
    out = run(tmp, "train")
    rd = tmp / "runs" / "t"
    check("training wrote latest.pt", (rd / "latest.pt").exists(), out[-800:])

    aside = tmp / "aside"
    aside.mkdir()
    champ_files = [n for n in ("champion.pt", "champion_actions.json") if (rd / n).exists()]
    for n in champ_files:                              # no champion: the latest.pt path
        (rd / n).replace(aside / n)
    out = run(tmp, "drive")
    lp = rd / "latest_play.txt"
    check("no champion: latest_play.txt written", lp.exists(),   # empty = full gas all lap (the fake records only changes)
          out[-800:])
    check("no champion: no play_result.json / play.txt",
          not (rd / "play_result.json").exists() and not (rd / "play.txt").exists())
    check("no champion: one line says how it ended", "Latest net lap" in out and "checkpoint" in out
          and "x=" in out and "latest_play.txt" in out, out[-800:])

    if "champion_actions.json" in champ_files:         # champion back: the replay path is unchanged
        for n in champ_files:
            (aside / n).replace(rd / n)
        lp.unlink()
        out = run(tmp, "drive")
        res = json.loads((rd / "play_result.json").read_text()) if (rd / "play_result.json").exists() else {}
        check("champion: replays champion_actions.json", res.get("source") == "champion_actions.json", out[-800:])
        check("champion: latest_play.txt not written", not lp.exists())
    else:
        print("SKIP champion replay (the 1-min fake run made no champion)")

    shutil.rmtree(tmp, ignore_errors=True)
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
