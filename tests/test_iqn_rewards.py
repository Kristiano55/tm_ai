"""IQN v1 new runs freeze the Linesight rewards in their own rewards.json (iqn.freeze_iqn_rewards).
Usage: python tests/test_iqn_rewards.py   (prints PASS / FAIL lines, exit 1 on failure; no game needed)"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]

import config as cfgmod  # noqa: E402
import common  # noqa: E402
import iqn  # noqa: E402
import rewards  # noqa: E402

FAILS = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f" ({extra})" if extra and not ok else ""))
    if not ok:
        FAILS.append(name)


def quiet(fn, *a):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = fn(*a)
    return r, buf.getvalue()


def fresh_dir(name):
    return Path(tempfile.mkdtemp(prefix="tmai_rw_" + name + "_"))


def main():
    cfg_new = {"algo": "iqn", "resume": True}

    # 1. new run -> rewards.json with the Linesight weights
    d = fresh_dir("new")
    wrote, log = quiet(iqn.freeze_iqn_rewards, cfg_new, d)
    f = d / "rewards.json"
    check("new IQN run writes rewards.json", wrote and f.exists())
    data = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    w = data.get("weights", {})
    check("preset is iqn_linesight", data.get("preset") == "iqn_linesight", repr(data.get("preset")))
    check("w_progress 0.03 and w_time 0.06",
          abs(float(w.get("w_progress", -1)) - 0.03) < 1e-9 and abs(float(w.get("w_time", -1)) - 0.06) < 1e-9,
          repr({k: w.get(k) for k in ("w_progress", "w_time")}))
    others = {k: w.get(k) for k in cfgmod.ALL_TERMS if k not in ("w_progress", "w_time")}
    check("every other term is 0", all(float(v or 0) == 0 for v in others.values()),
          repr({k: v for k, v in others.items() if float(v or 0)}))
    check("all Settings keys present with 0 (checkpoint, finish, stuck, offzone, ghost, hit)",
          all(k in w and float(w[k]) == 0 for k in ("w_checkpoint", "w_finish", "w_stuck", "w_offzone",
                                                    "ghost_weight", "w_hit")))
    check("log line written", "Linesight rewards" in log, log.strip())

    # 2. second call -> unchanged, no new-run line
    before = f.read_text(encoding="utf-8")
    wrote2, log2 = quiet(iqn.freeze_iqn_rewards, cfg_new, d)
    check("second call leaves rewards.json unchanged", not wrote2 and f.read_text(encoding="utf-8") == before)
    check("second call logs nothing", "Linesight" not in log2)

    # 3. existing run (model present, resume on, no rewards.json) -> not written
    e = fresh_dir("existing")
    (e / "latest.pt").write_bytes(b"fake")
    wrote3, _ = quiet(iqn.freeze_iqn_rewards, cfg_new, e)
    check("existing run (latest.pt, resume on) is not changed", not wrote3 and not (e / "rewards.json").exists())

    # 3b. same folder with resume off -> counts as a new run
    wrote3b, _ = quiet(iqn.freeze_iqn_rewards, {"algo": "iqn", "resume": False}, e)
    check("resume off on a folder with a model -> written", wrote3b and (e / "rewards.json").exists())

    # 4. other algorithms -> not written by this function
    for algo in ("iqn2", "ppo"):
        g = fresh_dir(algo)
        wrote4, _ = quiet(iqn.freeze_iqn_rewards, {"algo": algo, "resume": True}, g)
        check(f"algo {algo} is not frozen by freeze_iqn_rewards", not wrote4 and not (g / "rewards.json").exists())

    # 5. iqn_rewards settings -> not written
    s = fresh_dir("settings")
    wrote5, _ = quiet(iqn.freeze_iqn_rewards, {"algo": "iqn", "resume": True, "iqn_rewards": "settings"}, s)
    check("iqn_rewards settings -> not written", not wrote5 and not (s / "rewards.json").exists())

    # 6. common.run_rewards gives the frozen weights for the new run
    rw = common.run_rewards(d)
    check("run_rewards returns w_progress 0.03 / w_time 0.06 for the new run",
          rw is not None and abs(float(rw["w_progress"]) - 0.03) < 1e-9 and abs(float(rw["w_time"]) - 0.06) < 1e-9)

    # 7. break-even warning: silent for iqn_linesight, still fires for other frozen / Settings weights
    _, lg = quiet(rewards.reward_notice, d)
    check("no break-even warning for the Linesight run", "driving only pays" not in lg, lg.strip())
    check("reward_notice says the run keeps its saved weights", "keeps its saved weights" in lg, lg.strip())
    _, lg2 = quiet(rewards._reward_warnings, {"w_progress": 0.03, "w_time": 0.06, "w_finish": 50.0})
    check("break-even warning still fires without break_even=False", "driving only pays" in lg2, lg2.strip())

    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: " + ", ".join(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
