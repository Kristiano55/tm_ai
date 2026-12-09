"""Recall inputs: per-run layout decision (no game). Usage: python tests/test_recall_layout.py -> PASS/FAIL per check.
A new run takes the 'recall' setting; a run with a model keeps what its levels.json / iqn.json says (missing = off).
PPO: train_ppo.run_recall. IQN v1: iqn.layout_cfg writes/keeps iqn.json "recall"; IQN v2 is always off."""
import json, os, shutil, sys, tempfile, traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="tmai_recall_"))
for f in REPO.glob("*.py"):
    shutil.copy(f, TMP)
os.chdir(TMP)
sys.path[:0] = [str(REPO / "tests"), str(TMP)]
(TMP / "config.json").write_text(json.dumps({"map": "x", "run": "t", "envs": 1}))

import train_ppo as P  # noqa: E402
import iqn  # noqa: E402

RESULTS = []


def check(fn):
    try:
        fn()
        RESULTS.append(True)
        print(f"PASS {fn.__name__}")
    except Exception:
        RESULTS.append(False)
        print(f"FAIL {fn.__name__}")
        traceback.print_exc()


def fresh_dir(name):
    d = TMP / "runs" / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    return d


def ppo_model(d):
    (d / "latest.zip").write_bytes(b"x")


def test_ppo_new_run_follows_setting():
    d = fresh_dir("ppo_new")
    assert P.run_recall({"recall": True}, d) is True
    assert P.run_recall({"recall": False}, d) is False
    assert P.run_recall({}, d) is False


def test_ppo_model_without_key_is_off():
    d = fresh_dir("ppo_old")
    ppo_model(d)
    (d / "levels.json").write_text(json.dumps({"steer": [0.0], "obs_base": 564}))
    assert P.run_recall({"recall": True}, d) is False      # resumes byte-identically
    d2 = fresh_dir("ppo_old_nolv")
    ppo_model(d2)                                           # model, no levels.json at all
    assert P.run_recall({"recall": True}, d2) is False


def test_ppo_model_keeps_saved_flag():
    d = fresh_dir("ppo_saved")
    ppo_model(d)
    (d / "levels.json").write_text(json.dumps({"recall": True}))
    assert P.run_recall({"recall": False}, d) is True      # setting changes later do not apply


def test_ppo_champion_only_counts_as_model():
    d = fresh_dir("ppo_champ")
    (d / "champion.zip").write_bytes(b"x")
    (d / "levels.json").write_text(json.dumps({"recall": True}))
    assert P.run_recall({"recall": False}, d) is True


def test_iqn_new_run_takes_setting():
    d = fresh_dir("iqn_new")
    on = iqn.layout_cfg({"algo": "iqn", "recall": True, "resume": True}, d, quiet=True)
    assert on["_recall"] is True
    off = iqn.layout_cfg({"algo": "iqn", "recall": False, "resume": True}, d, quiet=True)
    assert off["_recall"] is False


def test_iqn_existing_without_key_is_off():
    d = fresh_dir("iqn_old")
    (d / "latest.pt").write_bytes(b"x")
    (d / "iqn.json").write_text(json.dumps({"n_act": 63, "levels": 21, "modes": 3}))
    assert iqn.layout_cfg({"algo": "iqn", "recall": True, "resume": True}, d, quiet=True)["_recall"] is False


def test_iqn_existing_keeps_saved_flag():
    d = fresh_dir("iqn_saved")
    (d / "latest.pt").write_bytes(b"x")
    (d / "iqn.json").write_text(json.dumps({"n_act": 63, "recall": True}))
    assert iqn.layout_cfg({"algo": "iqn", "recall": False, "resume": True}, d, quiet=True)["_recall"] is True


def test_iqn2_always_off():
    d = fresh_dir("iqn2_new")
    assert iqn.layout_cfg({"algo": "iqn2", "recall": True, "resume": True}, d, quiet=True)["_recall"] is False


CHECKS = [test_ppo_new_run_follows_setting, test_ppo_model_without_key_is_off, test_ppo_model_keeps_saved_flag,
          test_ppo_champion_only_counts_as_model, test_iqn_new_run_takes_setting,
          test_iqn_existing_without_key_is_off, test_iqn_existing_keeps_saved_flag, test_iqn2_always_off]

if __name__ == "__main__":
    for c in CHECKS:
        check(c)
    print(f"{sum(RESULTS)} of {len(RESULTS)} passed")
    sys.exit(0 if all(RESULTS) else 1)
