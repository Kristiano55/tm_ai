"""Collapse guard: notices when a training run stops finishing laps (caelid_8: full-lap finishes 93% -> 0% within 2 min
after a new champion changed the target line, and nothing noticed for 50 min) and undoes the last change.

Fed every finished training lap of the MAIN process (CollapseGuard.add), asked after each lap (check). Only full laps
count (not mid-track starts, not pool laps, not "car restarted" / "gym lost"). IQN passes greedy=True/False: when the
window holds exploitation laps, only those count; PPO passes None (all full laps).

Rules (time-based, wall clock):
- rate = finished / counted laps in the last 5 min; judged only with >= 20 laps in that window.
- healthy: rate >= 60 % once (time remembered, peak kept for the log line).
- collapse: after healthy, rate < 15 % continuously for 5 min. The 5 min start where the rolling rate first drops
  below 15 %, so the detection lags the drop by up to the window length (about 6 min for 70 % -> 0 %).
- action (at most one per 60 min, kept in run_dir/collapse.json): restore the last good target line through
  common.restore_target (skipped when that function is missing), then ask for a rollback to the champion with the
  ROLLBACK file (IQN learner and PPO callback both handle it). Then healthy is reset: it must be healthy again first.

FlatWatch (below): notices when a run on one map stops improving, so the IQN learner can lower its learning rate then.

Imports only common. Usage: python tests/test_collapse_guard.py, tests/test_flat_watch.py
"""
import json
import math
import os
from collections import deque
from pathlib import Path

import common

WINDOW_S = 300.0        # rolling window for the finish rate (5 min: caelid_8 would trip ~8 min after the drop)
MIN_LAPS = 20           # laps needed in the window before the rate counts
HEALTHY_RATE = 0.60
COLLAPSE_RATE = 0.15    # 0.25 fired twice on Sapphire_A, a run that finishes ~20 % of its laps on a normal day
COLLAPSE_HOLD_S = 300.0  # low rate must hold this long
COOLDOWN_S = 3600.0      # at most one action per hour
END_SKIP = ("car restarted", "gym lost")


class CollapseGuard:
    def __init__(self, run_dir, cfg, log=None):
        self.run_dir = Path(run_dir)
        self.on = bool(cfg.get("collapse_guard", True))
        self.log = log or (lambda **kw: None)
        self.laps = deque()            # (t, finished, greedy)
        self.healthy = False
        self.healthy_t = None
        self.peak = 0.0                # best rate of the current healthy phase (the 'from' of the log line)
        self.low_since = None
        self.state_file = self.run_dir / "collapse.json"
        self.last_action = common.read_json(self.state_file).get("last_action")

    def add(self, info, t, greedy=None):
        """One finished lap of the main process. greedy: IQN exploitation lap (True/False), None for PPO."""
        if not self.on or not info:
            return
        if info.get("mid") or info.get("pool") or info.get("end") in END_SKIP:
            return
        self.laps.append((float(t), bool(info.get("finished")), greedy))
        while self.laps and self.laps[0][0] < t - WINDOW_S:
            self.laps.popleft()

    def _rate(self, t):
        """(rate, n) over the window ending at t; rate None when fewer than MIN_LAPS laps."""
        win = [l for l in self.laps if l[0] >= t - WINDOW_S]
        if any(l[2] for l in win):          # IQN: exploitation laps only, when the run has them
            win = [l for l in win if l[2]]
        if len(win) < MIN_LAPS:
            return None, len(win)
        return sum(1 for l in win if l[1]) / len(win), len(win)

    def check(self, t):
        """Judge the window at time t. Returns None, or the action taken (dict) after performing it."""
        if not self.on:
            return None
        rate, n = self._rate(t)
        if rate is None:
            self.low_since = None           # no evidence either way: the low stretch must be continuous
            return None
        if not self.healthy:
            if rate >= HEALTHY_RATE:
                self.healthy, self.healthy_t, self.peak, self.low_since = True, t, rate, None
                self.log(k="collapse_guard", what="healthy", rate=round(rate, 3), n=n)
            return None
        self.peak = max(self.peak, rate)
        if rate >= COLLAPSE_RATE:
            self.low_since = None
            return None
        if self.low_since is None:
            self.low_since = t
        if t - self.low_since < COLLAPSE_HOLD_S:
            return None
        return self._act(t, rate)

    def _act(self, t, rate):
        from_pct, to_pct = round(self.peak * 100), round(rate * 100)
        self.healthy, self.low_since = False, None      # must be healthy again before another action
        if self.last_action is not None and t - self.last_action < COOLDOWN_S:
            self.log(k="collapse_guard", what="cooldown", frm=from_pct, to=to_pct)
            common.say(f"Collapse guard: finish rate {from_pct}% -> {to_pct}% for {int(COLLAPSE_HOLD_S // 60)} min, but the last action was "
                       f"{int((t - self.last_action) / 60)} min ago (one per hour): no action.")
            return None
        why = f"finish rate {from_pct}% -> {to_pct}% for {int(COLLAPSE_HOLD_S // 60)} min"
        restore = getattr(common, "restore_target", None)
        restored = False
        if restore is not None:
            try:
                restored = bool(restore(self.run_dir, why, self.log))
            except Exception as e:                       # the guard never stops training
                common.say(f"Collapse guard: restoring the target line failed ({str(e)[:80]})")
        champ = common.target_ms(self.run_dir)
        has_champ = (self.run_dir / "champion.pt").exists() or (self.run_dir / "champion.zip").exists()
        rolled = False
        if has_champ:
            (self.run_dir / "ROLLBACK").write_text("1")
            rolled = True
        self.last_action = t
        common.write_json(self.state_file, {"last_action": t, "why": why, "restored": restored, "rolled_back": rolled})
        self.log(k="collapse", frm=from_pct, to=to_pct, n=len(self.laps), restored=restored, rolled_back=rolled)
        parts = []
        parts.append("Restored the last good target line" if restored else "No saved target line to restore")
        if rolled:
            parts.append("rolling back to the champion's driving"
                         + (f" ({champ / 1000:.3f} s)" if champ else ""))
        else:
            parts.append("no champion yet, so no rollback")
        common.say(f"Collapse guard: {why}. " + ", ".join(parts) + ".")
        return {"why": why, "from": from_pct, "to": to_pct, "restored": restored, "rolled_back": rolled}


def tail(path, size=20_000_000):
    """The last events of an events.jsonl (20 MB: ~4M+ steps); broken lines are skipped, a file it can't read is empty."""
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - size))
            for line in f:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if isinstance(e, dict):
                    yield e
    except OSError:
        return


class FlatWatch:
    """When to lower the learning rate (iqn_lr_auto, IQN on one map; iqn.lr_hold applies it): once the usual lap, the median of
    the no-random laps from the start line, stops improving. Why: caelid_13's LR drop took that median from 44.90 to 44.34 s
    (less jitter), but a drop while a run still improves costs time, and no step count fits every map.
    It only holds the laps of the last steps (a restart gets them back from events.jsonl); the drop itself is in latest.pt."""

    W, EVERY, FROM, LAPS = 1_500_000, 200_000, 3_000_000, 60     # steps compared, between checks, the LR falls until FROM anyway
    FLAT, TRICK = (-0.01, 0.003), 0.03          # got worse = not flat; fast laps 3 % faster after the drop = it found something new

    def __init__(self, on, hold_m):
        self.on, self.hold, self.laps, self.next = bool(on), hold_m * 1e6, deque(), 0

    def add(self, steps, ms):
        """A no-random lap from the start line at this step count: its time, None = not finished."""
        self.laps.append((steps, ms or math.inf))
        while self.laps[0][0] < steps - 2 * self.W - 3 * self.EVERY:
            self.laps.popleft()

    def seed(self, src, steps):
        """The laps from before this start: src = events.jsonl or its events, steps = where the network is now. A lap gets
        the steps of the last "upd" event. Steps that go backwards (older network, from scratch) = the laps after that are void."""
        now, hold = math.inf, math.inf
        for e in (tail(src) if isinstance(src, (str, Path)) else src) if self.on else ():
            k = e.get("k")
            if k == "upd":
                now = int(e.get("steps") or 0)
                while self.laps and self.laps[-1][0] > now:
                    self.laps.pop()
            elif k == "start":                       # laps after that session's own iqn_lr_hold_m were driven at a lower LR already
                hold = float((e.get("cfg") or {}).get("iqn_lr_hold_m") or math.inf) * 1e6
            elif k == "lap" and now <= steps and now < hold and e.get("greedy") and not e.get("mid"):
                self.add(now, e.get("ms"))
            elif k in ("collapse", "swap") or (k == "lr" and not e.get("drop")):         # the same as while training
                self.laps.clear()

    def median(self, end, q=0.5):
        """The usual lap (ms) in the W steps up to end; None = can't tell (too early, few laps, half of them not finished).
        q 0.1 = a fast lap: the tenth that is fastest; finishing more often hardly moves it."""
        ms = sorted(m for s, m in self.laps if end - self.W < s <= end)
        med = ms[int(q * len(ms))] if len(ms) >= self.LAPS and end - self.W >= self.FROM else math.inf
        return med if med < math.inf else None

    def gain(self, end):
        """How much faster (share) the usual lap got from the W steps before to the W steps up to end, None = can't tell."""
        old, new = self.median(end - self.W), self.median(end)
        return 1 - new / old if old and new else None

    def check(self, steps, drop, drop_ms):
        """drop / drop_ms: where the LR started to fall and a fast lap then (0 = not yet). None = no change, else
        (new drop, fast lap in ms, log line); new drop 0 = back to the normal schedule. Fast laps decide that: the usual
        lap also gets 3 % faster when a run that finished 60 % of its laps just gets steadier."""
        if not self.on or steps < self.next or steps >= self.hold:       # from iqn_lr_hold_m on it falls anyway
            return None
        self.next = steps + self.EVERY
        med, fast = self.median(steps), self.median(steps, 0.1)
        if drop:
            old = self.median(steps - self.W, 0.1)              # 3 % within W: many small steps don't add up to a trick
            if steps < drop + self.W or not fast or not old or fast > min(old, drop_ms) * (1 - self.TRICK):
                return None
            self.laps.clear()
            return 0, round(fast), (f"Its fast laps are {1 - fast / drop_ms:.0%} faster than when it had stopped improving ({fast / 1000:.2f} s): "
                                   "it found something new, so it learns in normal steps again.")
        g = [self.gain(steps - j * self.EVERY) for j in range(3)]        # three checks in a row
        if not all(x is not None and self.FLAT[0] < x < self.FLAT[1] for x in g):
            return None
        return steps, round(fast), (f"The usual lap stopped improving ({med / 1000:.2f} s, {abs(g[0]):.1%} {'faster' if g[0] > 0 else 'slower'} "
                                   f"over the last {self.W / 1e6:g}M steps): from now on it learns in smaller steps, which makes its driving steadier.")
