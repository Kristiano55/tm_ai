"""Checked target switches (common.save_good_target / restore_target / target_check_update / promote_ok / line_try).
Usage: python tests/test_target_check.py   (prints PASS / FAIL lines, exit 1 on failure; no game needed)"""
import contextlib
import io
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]

import common  # noqa: E402
import config  # noqa: E402
import rewards  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def quiet(fn, *a, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = fn(*a, **kw)
    return r, buf.getvalue()


def make_run(d, champ_ms, line_tag):
    """A run folder with a target (line, profile, champion trace, own line) that is identifiable by line_tag."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "centerline.npy", np.full((5, 3), float(line_tag)))
    np.save(d / "profile.npy", np.full((4, 2), float(line_tag)))
    np.save(d / "champ_trace.npy", np.full((12, 5), float(line_tag)))
    common.write_json(d / "centerline.json", {"ms": champ_ms, "own": True})
    common.write_json(d / "profile.json", {"ms": champ_ms})
    common.write_json(d / "own_line.json", {"on": True, "tag": line_tag})
    common.write_json(d / "best.json", {"champion_ms": champ_ms})
    common.write_json(d / "champion_actions.json", {"ms": champ_ms, "tag": line_tag})
    return d


def tag_of(d):
    return float(np.load(d / "centerline.npy")[0, 0])


def fin(ms):
    return {"info": {"finished": True, "race_ms": ms}}


def fail(ms):
    return {"info": {"finished": False, "race_ms": None}}


class Env:
    """Just what rewards.champion_test needs: each drive() leaves a lap of `ms` behind."""
    guide, ticks, hist, acts = False, 5, [], []
    g = types.SimpleNamespace(export=None)

    def _load_line(self):
        pass

    def _offer_profile(self, ms):
        pass


def one_test(d, laps, cfg=None):
    """One champion test; laps = race ms per try (None = crashed). Returns (event, network saved?, what it printed)."""
    env, it, ev, saved = Env(), iter(laps), {}, []

    def drive(seed):
        ms = next(it)
        env.hist, env.acts = [[0.0, 0.0, 10.0 * i, 5.0 * i, float(ms or 0)] for i in range(12)], [[ms or 0]]
        env.g.export = lambda: types.SimpleNamespace(finish_ms=ms, actions=[])
        return {"finished": ms is not None, "race_ms": ms, "cp": 0, "end": None if ms else "stuck"}

    _, out = quiet(rewards.champion_test, env, {**config.DEFAULTS, **(cfg or {})}, d, drive, len(laps), lambda: saved.append(1),
                   lambda **k: ev.update(k) if k["k"] == "test" else None, {"bad": 0, "tests": 0, "warned": False})
    return ev, bool(saved), out


def champion_and_target(tmp):
    """A faster test is always the champion; line + network only follow a test with enough finished tries."""
    d = tmp / "champ"
    d.mkdir()
    lap = lambda: float(np.load(d / "champ_trace.npy")[0, 4])
    ev, net, _ = one_test(d, [35066, None, None])
    check("first finish: champion and target", ev["promoted"] and net and lap() == 35066)
    ev, net, out = one_test(d, [34375, None, None])
    best = common.read_json(d / "best.json")
    check("faster with 1 of 3 finished: champion, target stays", ev["promoted"] and ev["champ_ms"] == 34375 and not net
          and lap() == 35066 and best["champion_ms"] == 34375 and best["target_ms"] == 35066
          and common.read_json(d / "champion_actions.json")["ms"] == 34375 and "the target line stays" in out, f"{ev} {best} {out}")
    ev, net, out = one_test(d, [34700, 34800, None])
    check("reliable, slower than that lap but faster than the target: target only", not ev["promoted"] and net and lap() == 34700
          and ev["champ_ms"] == 34375 and common.target_ms(d) == 34700 and "new target line" in out, f"{ev} {out}")
    ev, net, _ = one_test(d, [34000, 34100, 34050])
    check("faster and reliable: both", ev["promoted"] and net and lap() == 34000 and common.target_ms(d) == 34000)
    ev, net, _ = one_test(d, [34200, 34300, 34250])
    check("slower: neither", not ev["promoted"] and not net and lap() == 34000)
    common.write_json(d / "best.json", {"champion_ms": 34000})            # a run from before target_ms
    ev, net, _ = one_test(d, [33900, 33950, None])
    check("run from before: both", ev["promoted"] and net and common.target_ms(d) == 33900)
    r = {"rollback_after": 1, "rollback_margin_s": 1.0}
    one_test(d, [31000, None, None])                                        # a lucky lap, 2.9 s faster
    (d / "net").write_text("x")
    env_st = {"bad": 0, "tests": 0, "warned": False}
    env, laps = Env(), iter([34000])
    env.g.export = lambda: types.SimpleNamespace(finish_ms=34000, actions=[])
    env.hist = [[0.0, 0.0, 10.0 * i, 5.0 * i, 0.0] for i in range(12)]
    quiet(rewards.champion_test, env, {**config.DEFAULTS, **r}, d, lambda s: {"finished": True, "race_ms": next(laps)}, 1, lambda: None,
          lambda **k: None, env_st, 0, d / "net")
    check("a normal test after a lucky champion is not a bad test", env_st["bad"] == 0 and not (d / "ROLLBACK").exists())


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        # 1. save / restore round trip
        d = make_run(tmp / "rt", 44900, 1.0)
        ok_save, _ = quiet(common.save_good_target, d)
        check("save_good_target writes target_good/ with meta", ok_save and (d / "target_good" / "meta.json").exists())
        check("target_good has every target file",
              all((d / "target_good" / n).exists() for n in common.TARGET_FILES if (d / n).exists()))
        # the bad champion arrives: new line, new champion, check pending
        make_run(d, 45066, 2.0)
        common.write_json(d / "best.json", {"champion_ms": 45066})
        common.target_check_start(d, {"target_check": True}, 45066)
        ok_r, lg = quiet(common.restore_target, d, "test", None)
        check("restore_target returns True", ok_r is True)
        check("restored line is the good one", tag_of(d) == 1.0)
        check("restored profile/own_line/champ_trace are the good ones",
              float(np.load(d / "profile.npy")[0, 0]) == 1.0 and common.read_json(d / "own_line.json").get("tag") == 1.0
              and float(np.load(d / "champ_trace.npy")[0, 0]) == 1.0)
        check("the newest champion's recorded lap stays (Play champion)",
              common.read_json(d / "champion_actions.json").get("tag") == 2.0)
        check("champion itself not reverted (best.json keeps 45066)",
              common.read_json(d / "best.json").get("champion_ms") == 45066)
        check("target_block.json names the bad champion",
              common.read_json(d / "target_block.json").get("blocked_ms") == 45066)
        check("check file removed by the restore", not (d / "target_check.json").exists())
        check("restore message names both times", "45.066" in lg and "44.900" in lg, lg.strip())

        # restore without a target_good is a no-op
        e = make_run(tmp / "none", 40000, 3.0)
        check("restore_target without target_good -> False", quiet(common.restore_target, e, "x")[0] is False)

        # absent-in-backup line files are deleted on restore, other files are left alone
        f = make_run(tmp / "absent", 44000, 4.0)
        (f / "profile.npy").unlink()
        (f / "profile.json").unlink()
        quiet(common.save_good_target, f)
        np.save(f / "profile.npy", np.zeros((2, 2)))
        common.write_json(f / "profile.json", {"ms": 1})
        quiet(common.restore_target, f, "absent")
        check("line file missing in the backup is deleted on restore",
              not (f / "profile.npy").exists() and not (f / "profile.json").exists())

        # 2. check counter reverts after 2 failed tests
        g = make_run(tmp / "fails", 44900, 1.0)
        quiet(common.save_good_target, g)
        make_run(g, 45066, 2.0)
        common.write_json(g / "best.json", {"champion_ms": 45066})
        common.target_check_start(g, {}, 45066)
        r1, _ = quiet(common.target_check_update, g, False)
        check("1 failed test: still checking", r1 is None and (g / "target_check.json").exists())
        r2, _ = quiet(common.target_check_update, g, True)
        check("1 fail + 1 pass: still checking", r2 is None and (g / "target_check.json").exists())
        r3, _ = quiet(common.target_check_update, g, False)
        check("2 failed tests within the first 3 -> reverted", r3 == "reverted" and tag_of(g) == 1.0)
        check("reverted check file removed", not (g / "target_check.json").exists())

        # 3. proven after 3 tests with < 2 fails
        h = make_run(tmp / "proven", 44900, 1.0)
        quiet(common.save_good_target, h)
        make_run(h, 45066, 2.0)
        common.target_check_start(h, {}, 45066)
        res = [quiet(common.target_check_update, h, x)[0] for x in (True, False, True)]
        check("3 tests with 1 fail -> proven", res == [None, None, "proven"], str(res))
        check("proven: check file removed, target kept (tag 2.0)",
              not (h / "target_check.json").exists() and tag_of(h) == 2.0)
        check("proven: no block written", not (h / "target_block.json").exists())

        # 4. block prevents rebuild from the same champion; a new champion clears it
        b = make_run(tmp / "block", 45066, 2.0)
        common.write_json(b / "target_block.json", {"blocked_ms": 45066})
        check("build_own_line refuses the blocked champion", common.build_own_line(b) is None)
        common.target_promote_begin(b, {"target_check": True}, 44800)
        check("a new champion (promotion begin) clears the block", not (b / "target_block.json").exists())

        # 5. a promotion while a check is pending does not save the unproven target as good
        p = make_run(tmp / "pending", 44900, 1.0)
        quiet(common.save_good_target, p)
        make_run(p, 45066, 2.0)
        common.target_check_start(p, {}, 45066)
        quiet(common.target_promote_begin, p, {"target_check": True}, 44800)
        check("pending check: target_good still the proven line (tag 1.0)",
              float(np.load(p / "target_good" / "centerline.npy")[0, 0]) == 1.0)
        # target_check_on False: nothing is saved
        q = make_run(tmp / "off", 44900, 1.0)
        quiet(common.target_promote_begin, q, {"target_check": False}, 44800)
        check("target_check False -> no target_good", not (q / "target_good").exists())
        check("target_check default is on", common.target_check_on({}) is True)

        champion_and_target(tmp)

        # 6. a reliable target needs promote_min_finish of the tries
        check("2 of 8 finished is not promotable", common.promote_ok(2, 8, {}) is False)
        check("4 of 8 finished is promotable (default 0.5)", common.promote_ok(4, 8, {}) is True)
        check("1 of 1 finished is promotable", common.promote_ok(1, 1, {}) is True)
        check("promote_min_finish 0.25 lets 2 of 8 through", common.promote_ok(2, 8, {"promote_min_finish": 0.25}))

        best = fin(44900)
        greedy_close = fin(45100)
        greedy_far = fin(45500)
        check("line_try uses the no-random try within 0.3 s", common.line_try([greedy_close, best], best) is greedy_close)
        best_far = fin(44900)
        check("line_try falls back to the best try when the no-random try is 0.6 s slower",
              common.line_try([greedy_far, best_far], best_far) is best_far)
        check("line_try: no-random try not finished -> best",
              common.line_try([fail(0), best], best) is best)

    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: " + ", ".join(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
