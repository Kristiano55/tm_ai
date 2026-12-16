"""StuckWatch checkpoint hint (no game). Usage: python tests/test_stuck_cp.py -> PASS/FAIL per check, exit 1 on failure.
200 laps from the start line, none finished, >= 80 % ending before the same checkpoint -> one hint, only once the
watch is 15 min old, at most once per 10 min; a finished spawn lap in the window -> none; mid-start laps ignored."""
import sys, traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "tests"), str(REPO)]

import env  # noqa: E402

NOW = [1000.0]
env.time.time = lambda: NOW[0]
SAID = []
env.say = lambda m, *a, **k: SAID.append(m)
RESULTS = []


def check(name, fn):
    try:
        fn()
        RESULTS.append(True)
        print(f"PASS {name}")
    except Exception:
        RESULTS.append(False)
        print(f"FAIL {name}")
        traceback.print_exc()


def lap(i, cp=0, fin=False, mid=False, **kw):    # ends spread over 150 m, not one 30 m spot (old hint stays quiet)
    return {"x": 10.0, "z": 5.0 + 0.75 * (i % 200), "cp": cp, "finished": fin, "mid": mid, "end": "stuck", **kw}


def hints():
    return [m for m in SAID if "laps from the start line" in m]


def fresh():
    SAID.clear()
    NOW[0] = 1000.0
    return env.StuckWatch()


def t_timing():
    w = fresh()
    for i in range(200):
        w.add(lap(i))
    NOW[0] += 14 * 60
    for i in range(50):
        w.add(lap(i))
    assert not hints(), SAID
    NOW[0] += 2 * 60                               # watch now 16 min old
    for i in range(50):
        w.add(lap(i))
    assert len(hints()) == 1, SAID
    assert "ended before checkpoint 1" in hints()[0] and "100%" in hints()[0], hints()
    assert not any("within 30 m" in m for m in SAID), SAID
    NOW[0] += 5 * 60                               # once per 10 min
    for i in range(50):
        w.add(lap(i))
    assert len(hints()) == 1, SAID
    NOW[0] += 6 * 60
    w.add(lap(0))
    assert len(hints()) == 2, SAID


def t_finished():
    w = fresh()
    NOW[0] += 20 * 60
    w.add(lap(0, cp=2, fin=True))
    for i in range(199):
        w.add(lap(i))
    assert not hints(), SAID
    w.add(lap(0))                                  # the finished lap drops out of the window
    assert len(hints()) == 1, SAID


def t_mid_ignored():
    w = fresh()
    NOW[0] += 20 * 60
    for i in range(150):
        w.add(lap(i))
    for i in range(300):                           # mid-track starts: neither fill nor break the window
        w.add(lap(i, cp=3, fin=True, mid=True))
    assert not hints(), SAID
    for i in range(50):
        w.add(lap(i))
    assert len(hints()) == 1, SAID


def t_map_and_share():
    w = fresh()
    NOW[0] += 20 * 60
    for i in range(200):
        w.add(lap(i, cp=1 if i < 170 else 0, map="saphire_ab12"))
    h = hints()
    assert len(h) == 1 and h[0].startswith("saphire_ab12: Hint: 85%") and "checkpoint 2" in h[0], h


def t_spread():
    w = fresh()
    NOW[0] += 20 * 60
    for i in range(200):
        w.add(lap(i, cp=i % 3))                    # no checkpoint holds 80 %
    assert not hints(), SAID


check("hint_only_after_15_min_and_once_per_10_min", t_timing)
check("finished_spawn_lap_blocks_hint", t_finished)
check("mid_start_laps_ignored", t_mid_ignored)
check("base_map_prefix_and_share", t_map_and_share)
check("no_hint_when_spread_over_checkpoints", t_spread)
print(f"{sum(RESULTS)}/{len(RESULTS)} passed")
sys.exit(0 if all(RESULTS) else 1)
