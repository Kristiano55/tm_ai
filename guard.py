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

Imports only common. Usage: python tests/test_collapse_guard.py
"""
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
        champ = common.read_json(self.run_dir / "best.json").get("champion_ms")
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
