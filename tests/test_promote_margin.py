"""promote_margin_ms (common.promote_margin_note): a faster test must beat the champion by more than the margin.
Usage: python tests/test_promote_margin.py   (PASS / FAIL lines, exit 1 on failure; no game needed)"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]

import common  # noqa: E402
import config  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def ok(ms, champ, cfg):
    return common.promote_margin_note(ms, champ, cfg) == ""


# margin 0 (and missing setting) = old rule: any faster time counts
check("margin 0: 1 ms faster promoted", ok(44999, 45000, {"promote_margin_ms": 0}))
check("missing setting: 1 ms faster promoted", ok(44999, 45000, {}))
check("missing cfg: 1 ms faster promoted", ok(44999, 45000, None))
# margin 10
note = common.promote_margin_note(44995, 45000, {"promote_margin_ms": 10})
check("margin 10: 5 ms faster not promoted", note != "", note)
check("note text", "5 ms faster than the champion: not promoted (margin 10 ms)" in note, note)
check("margin 10: exactly 10 ms faster not promoted", not ok(44990, 45000, {"promote_margin_ms": 10}))
check("margin 10: 11 ms faster promoted", ok(44989, 45000, {"promote_margin_ms": 10}))
# first champion always counts
check("first champion promoted (huge margin)", ok(60000, None, {"promote_margin_ms": 1000}))
# config: default 0, clamp 0..1000
cfg = config.coerce({})
check("default 0", cfg.get("promote_margin_ms") == 0, cfg.get("promote_margin_ms"))
check("clamp high", config.coerce({"promote_margin_ms": 5000})["promote_margin_ms"] == 1000)
check("clamp low", config.coerce({"promote_margin_ms": -3})["promote_margin_ms"] == 0)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
