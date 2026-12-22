"""Collapse guard (guard.py) with synthetic lap infos and timestamps.
Usage: python tests/test_collapse_guard.py   (PASS / FAIL lines, exit 1 on failure; no game needed)"""
import contextlib
import io
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]

import common  # noqa: E402
from guard import CollapseGuard  # noqa: E402

FAILS = []
MIN = 60.0
T0 = 1_000_000.0
LAP_EVERY = 10.0          # seconds between finished laps (60 laps per 10 min window)


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f" ({extra})" if extra and not ok else ""))
    if not ok:
        FAILS.append(name)


def drive(guard, start, minutes, finish_pattern, mid=False, end="timeout"):
    """Feed laps every LAP_EVERY s from start for `minutes`; finish_pattern(i) -> finished?. Returns actions + times."""
    acts, n = [], int(minutes * MIN / LAP_EVERY)
    for i in range(n):
        t = start + i * LAP_EVERY
        info = {"finished": bool(finish_pattern(i)), "race_ms": 45000, "end": "finished" if finish_pattern(i) else end,
                "mid": 1 if mid else 0}
        guard.add(info, t)
        a = guard.check(t)
        if a:
            acts.append((t, a))
    return acts, start + n * LAP_EVERY


def fresh(cfg=None):
    d = Path(tempfile.mkdtemp(prefix="cg_"))
    (d / "best.json").write_text('{"champion_ms": 45066}')
    (d / "champion.pt").write_text("x")
    restored = []

    def fake_restore(run_dir, why, log=None):
        restored.append(why)
        return True

    return d, restored, fake_restore


def quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


def main():
    real_restore = getattr(common, "restore_target", None)
    seventy = lambda i: i % 10 < 7          # 70 % finishes
    zero = lambda i: False
    try:
        # 1. healthy 70 % then 0 % for a long time: exactly one action, ROLLBACK + restore
        d, restored, common.restore_target = fresh()
        g = CollapseGuard(d, {}, log=lambda **kw: None)
        acts, t = quiet(drive, g, T0, 15, seventy)
        acts2, t = quiet(drive, g, t, 40, zero)
        acts = acts + acts2
        check("collapse: healthy 70% then 0% -> exactly one action", len(acts) == 1, f"{len(acts)} actions")
        check("collapse: ROLLBACK file written", (d / "ROLLBACK").exists())
        check("collapse: restore_target called once", len(restored) == 1, str(restored))
        when = (acts[0][0] - T0) / MIN if acts else -1
        check("collapse: fires within the lag (10 min hold + window, < 35 min)", 0 < when < 35, f"at {when:.1f} min")
        check("collapse: state written to collapse.json", (d / "collapse.json").exists())
        check("collapse: log line text", bool(acts) and 60 <= acts[0][1]["from"] <= 80 and acts[0][1]["to"] == 0,
              str(acts[:1]))

        # 1b. a hard map (20 % finishes on a normal day) with one lucky 70 % stretch: no false alarm (Sapphire_A)
        d, restored, common.restore_target = fresh()
        g = CollapseGuard(d, {}, log=lambda **kw: None)
        acts, t = quiet(drive, g, T0, 15, seventy)
        acts2, t = quiet(drive, g, t, 40, lambda i: i % 5 == 0)
        check("20% finishes after a lucky stretch: no action", g.healthy and not acts + acts2)

        # 2. never healthy (0 % from the start): no action
        d, restored, common.restore_target = fresh()
        g = CollapseGuard(d, {}, log=lambda **kw: None)
        acts, t = quiet(drive, g, T0, 60, zero)
        check("never healthy: no action", not acts and not restored and not (d / "ROLLBACK").exists())

        # 3. mid-track starts and car restarts are ignored
        d, restored, common.restore_target = fresh()
        g = CollapseGuard(d, {}, log=lambda **kw: None)
        acts, t = quiet(drive, g, T0, 15, seventy)
        acts2, t = quiet(drive, g, t, 40, zero, mid=True)
        acts3, t = quiet(drive, g, t, 40, zero, end="car restarted")
        check("mid-start and car-restarted laps ignored: no action", not (acts2 + acts3), str(acts2 + acts3)[:80])

        # 4. second collapse within 60 min of the first: no action; state survives a restart
        d, restored, common.restore_target = fresh()
        g = CollapseGuard(d, {}, log=lambda **kw: None)
        acts, t = quiet(drive, g, T0, 15, seventy)
        a1, t = quiet(drive, g, t, 40, zero)
        first = a1[0][0] if a1 else None
        acts += a1
        a_heal, t = quiet(drive, g, t, 12, seventy)
        a2, t = quiet(drive, g, t, 40, zero)
        check("second collapse within 60 min: no action", len(acts) == 1 and len(a2) == 0 and len(a_heal) == 0,
              f"{len(acts)} + {len(a2)}")
        g_again = CollapseGuard(d, {}, log=lambda **kw: None)
        check("restart keeps the last action time", g_again.last_action == first and first is not None,
              f"{g_again.last_action} vs {first}")
        # 5. after the hour has passed a new healthy + collapse acts again
        a_heal, t = quiet(drive, g, t, 15, seventy)
        a3, t = quiet(drive, g, t, 40, zero)
        check("collapse again after 60 min: acts", len(a3) == 1, f"{len(a3)} actions")

        # 6. no restore_target function: rollback still happens
        common.restore_target = None
        del common.restore_target
        d, restored, _ = fresh()
        g = CollapseGuard(d, {}, log=lambda **kw: None)
        acts, t = quiet(drive, g, T0, 15, seventy)
        acts2, t = quiet(drive, g, t, 40, zero)
        check("no restore_target: rollback still written", len(acts + acts2) == 1 and (d / "ROLLBACK").exists())
    finally:
        if real_restore is not None:
            common.restore_target = real_restore

    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: " + ", ".join(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
