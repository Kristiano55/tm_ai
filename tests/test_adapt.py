"""Adaptive rewards (rewards.Adapt + iqn.nstep_target): python tests/test_adapt.py"""
import os
import sys
import tempfile
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
os.environ["TMAI_ADAPT_S"] = "0"
import numpy as np
import iqn
import tm_ai as T
import common

c0, wp, dt = 0.06, 0.03, 0.05
pay = lambda v: wp * v * dt - c0
r = np.array([[pay(200)] * 3, [pay(150)] * 3, [pay(200)] * 3, [pay(200), pay(40), 0], [pay(200)] * 3, [2.0] * 3], np.float32)
k, end = np.array([3, 3, 3, 2, 3, 3]), np.array([0, 0, 2, 1, 0, 0])
tau, c = np.array([3, 3, 3, 3, 9, 3]), np.full(6, c0, np.float32)
vp = np.array([pay(200), pay(150), pay(200), pay(200), pay(200), pay(200)])
a = iqn.nstep_target(r, k, end, c, tau, 1.0, 100, "minirace")
b = iqn.nstep_target(r, k, end, c, tau, 1.0, 100, "minirace", 0.0, 1.0, vp)
assert all(np.array_equal(x, y) for x, y in zip(a, b)), "neutral must equal the old target"
R = iqn.nstep_target(r, k, end, c, tau, 1.0, 100, "minirace", 40.0, 2.0, vp)[0] - a[0]
assert np.isclose(R[0], 40 * pay(200)) and np.isclose(R[1], 40 * pay(150)), R       # faster at the end = worth more
assert np.isclose(R[2], -2 * c0 * 40) and R[2] < R[1], R                             # a crash never beats going on
assert np.isclose(R[3], 40 * pay(200)), R                                            # finish: the speed before it
assert R[4] == 0, R                                                                  # goes on: bootstrapped as before
assert R[5] <= 40 * (1.1 * wp * 200 * dt - c0) + 1e-6, R                             # paid-out skipped stretch is capped
# two lines through 2.5 s: a 16 m shortcut that leaves 30 % slower for the last 0.3 s, or the wide line at full speed
tight = np.array([pay(80)] * 20 + [pay(80) + 16 * wp] + [pay(80)] * 23 + [pay(56)] * 6, np.float32)
wide = np.full(50, pay(80), np.float32)
one = lambda ex: iqn.nstep_target(np.stack([tight, wide]), np.array([50, 50]), np.zeros(2, int), np.full(2, c0),
                                  np.array([50, 50]), 1.0, 50, "minirace", ex, 1.0, np.full(2, pay(80)))[0]
assert one(0.0)[0] > one(0.0)[1] and one(40.0)[0] < one(40.0)[1], (one(0.0), one(40.0))
print("PASS target (exit speed flips the choice to the faster exit)")

d = Path(tempfile.mkdtemp())
common.write_json(d / "rewards.json", {"weights": {"w_progress": wp, "w_time": c0}})
import rewards
rewards.run_rewards = lambda _: {"w_progress": wp, "w_time": c0}
cfg = {"iqn_adapt": True, "_iqn_horizon": "minirace"}
A = T.Adapt(d, cfg)
A.add({"finished": True, "race_ms": 30000, "cps": [10000, 20000]})
A.add({"finished": False, "race_ms": 0, "cps": [9000, 18000]})             # section 2 then crashed: only section 1 counts
A.add({"finished": True, "mid": True, "race_ms": 8000})                      # a practice start that finished: ignored
assert A.best == {0: 9000, 1: 10000, 2: 10000} and A.n == 3, A.best
ex, fx, tot = A.target(29000, 20000)
assert tot == 29000 and ex == 2.0 and fx == 1.0                            # champion = its best sections: speed missing
ex, fx, _ = A.target(33000, 29000)
assert ex < 0.2 and fx > 2.8, (ex, fx)                                     # sections level with the PB: joining missing
assert A.target(None, 20000)[0] == 0.0
for _ in range(3):
    A.update(29000, 20000, now=A.t + 1)
assert A.exit_s == 0.75 and A.fail_x == 1.0
B = T.Adapt(d, dict(cfg, iqn_adapt=False))                                  # turned off: back to neutral in steps
assert B.exit_s == 0.75 and B.best == A.best
for _ in range(4):
    B.update(29000, 20000, now=B.t + 1)
assert B.exit_s == 0.0 and common.read_json(d / "adapt.json")["exit_s"] == 0.0
rewards.run_rewards = lambda _: {"w_progress": wp, "w_time": c0, "w_finish": 50}
assert not T.Adapt(d, cfg).on                                              # bonuses in the rewards: stays off
print("PASS adapt")
