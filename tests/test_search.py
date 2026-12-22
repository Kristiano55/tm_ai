"""Search state machine against a fake deterministic 1-D car (message table of docs/plans/search_update.md)."""
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfgmod
import search as S

L, M = 5, 3          # steering levels, throttle modes
H, C, K = 6, 2, 4


class Car:
    """x += speed; speed + 1 on gas. Reward = speed, + 2 when steering level 3. Lap limit at T steps (end 0)."""
    def __init__(self, T=1000):
        self.T, self.trial, self.snap = T, False, None
        self.reset()

    def reset(self):
        self.s = {"x": 0.0, "v": 1.0, "t": 0}

    def obs(self):
        return np.array([self.s["x"], self.s["v"]], np.float32)

    def step(self, k):
        lvl, m = divmod(int(k), M)
        s = self.s
        s["v"] += 1 if m == 0 else 0
        s["x"] += s["v"]
        s["t"] += 1
        r = s["v"] * 0.01 + (2.0 if lvl == 3 else 0.0)
        done = s["t"] >= self.T
        info = {"TimeLimit.truncated": True} if done else {}
        if done and not self.trial:
            self.reset()
        return self.obs(), r, done, info

    def handle(self, msg):
        if isinstance(msg, dict):
            if "branch" in msg:
                self.trial, self.snap = True, copy.deepcopy(self.s)
                return self.obs(), 0.0, False, {"restored": True}
            if "restore" in msg:
                self.s = copy.deepcopy(self.snap)
                return self.obs(), 0.0, False, {"restored": True}
            self.trial = False
            return self.step(msg["commit"])
        return self.step(msg)


GREEDY = 2 * M + 0
QROW = np.zeros(L * M); QROW[GREEDY] = 1.0


def run(s, car, n, log, calls):
    def qfn(o):
        calls.append(len(o))
        return np.zeros((len(o), L * M))
    obs, r, done, info = car.obs(), 0.0, False, {}
    for _ in range(n):
        kind = s.kind(0)
        msg = s.next(0, obs, QROW, r, done, info, qfn, (0 if info.get("TimeLimit.truncated") else 2) if done else None, 10)
        log.append((kind, msg, s.try_ended(0)))
        obs, r, done, info = car.handle(msg)


def make(tries=K, seed=0):
    return S.Search([0], tries, H, C, L, M, 0.06, np.random.default_rng(seed), None)


# message order + qfn once per branch + commit = winner's first C actions
s, car, log, calls = make(), Car(), [], []
run(s, car, 200, log, calls)
msgs = [m for _, m, _ in log]
assert msgs[:C] == [GREEDY] * C and msgs[C] == {"branch": True}
i, branches = C + 1, 0
while i < len(msgs) - 3 * H * K:
    for t in range(K):
        n = 0
        while not isinstance(msgs[i], dict):
            assert log[i + 1][0] == "try"
            i += 1; n += 1
        assert 1 <= n <= H and msgs[i] == {"restore": True} and log[i][2] and log[i][0] == "try", (i, msgs[i])
        i += 1
    assert "commit" in msgs[i] and log[i + 1][0] == "real"
    com = [msgs[i]["commit"]] + msgs[i + 1:i + C]
    assert all(isinstance(x, int) for x in com[1:]) and msgs[i + C] == {"branch": True}
    i += C + 1
    branches += 1
assert len(calls) == branches + (1 if len(calls) > branches else 0) and all(c == K for c in calls), calls
st = s.stats()
assert st["branches"] >= branches and st["offset"] + st["kept"] > 0, st   # steering level 3 pays: non-greedy wins
assert s.stats()["branches"] == 0

# commit equals the recorded winner's first C actions; elite carry-over into the kept try
s, car = make(), Car()
obs, r, done, info = car.obs(), 0.0, False, {}
seen = 0
for _ in range(300):
    msg = s.next(0, obs, QROW, r, done, info, lambda o: np.zeros((len(o), L * M)), None, 10)
    st = s.st[0]
    if isinstance(msg, dict) and "commit" in msg:
        w = st["win"]
        assert st["commit"] == st["res"][w][0][:C]
        win_acts = st["res"][w][0]
        nxt_elite = s.elite[0]
        if w and len(win_acts) >= H:
            assert nxt_elite == win_acts
            seen += 1
    if isinstance(msg, dict) and "branch" in msg and s.elite[0] is not None:
        spec = st["specs"][1]
        assert spec[0] == "kept" and spec[1] == s.elite[0][C:H]
    obs, r, done, info = car.handle(msg)
assert seen > 0

# failure scoring, margin, end code 0 scored like H
def decide(res, q=0.0):
    s = make(tries=len(res))
    st = s.st[0]
    calls = []
    def qfn(o):
        calls.append(len(o)); return np.full((len(o), L * M), q)
    st.update(specs=[("greedy",)] + [("offset",)] * (len(res) - 1), res=res)
    s._decide(0, st, qfn, 10)
    return st["win"], st["score"], calls

o = np.zeros(2, np.float32)
w, sc, _ = decide([([1] * H, "boot", o, [0.0] * H, H), ([2] * 2, "fail", o, [0.1, 0.1], 2)])
assert w == 0, sc                                     # early crash never beats a slow survivor
w, _, _ = decide([([1] * H, "boot", o, [0.0] * H, H), ([2] * H, "boot", o, [0.05] + [0.0] * (H - 1), H)])
assert w == 0                                         # within MARGIN -> greedy
w, _, _ = decide([([1] * H, "boot", o, [0.0] * H, H), ([2] * H, "boot", o, [0.2] + [0.0] * (H - 1), H)])
assert w == 1
w, sc, calls = decide([([1] * H, "boot", o, [0.0] * H, H), ([2] * 3, "boot", o, [0.0] * 3, 3),
                       ([3] * 2, "fin", o, [1.0, 1.0], 2)], q=5.0)
assert sc == [5.0, 5.0, 2.0] and calls == [2], (sc, calls)   # end 0 = H: + max q, qfn once on both

# reset on "car restarted"
s = make()
s.st[0].update(ph="tries", sent="try")
s.reset(0)
assert s.kind(0) == "real" and s.next(0, o, QROW, 0, False, {}, None, None, 10) == GREEDY

# lookahead setting: default = the old constant 1.5 s, clamped to 1..5 as float
v = lambda x: cfgmod.coerce({"iqn_search_s": x})["iqn_search_s"]
assert cfgmod.coerce({})["iqn_search_s"] == 1.5 and [v(x) for x in (0, "3", 99)] == [1.0, 3.0, 5.0]
assert isinstance(v(3), float) and v(0) > S.C_S

# one whole cycle at 3 s: 50 ms steps (60 / 10) and 30 ms steps (100 / 17)
for h, c in ((60, 10), (100, 17)):
    s = S.Search([0], K, h, c, L, M, 0.06, np.random.default_rng(0), None)
    car, log, calls = Car(), [], []
    run(s, car, c + 1 + K * (h + 1) + 1, log, calls)     # drive, branch, K tries + restores, commit
    res = s.st[0]["res"]
    run(s, car, c, log, calls)                           # rest of the commit, next branch
    msgs = [m for _, m, _ in log]
    assert msgs[c] == {"branch": True} and msgs[-1] == {"branch": True} and calls == [K]
    assert [j for j, m in enumerate(msgs) if m == {"restore": True}] == [c + (t + 1) * (h + 1) for t in range(K)]
    assert sum(x[2] for x in log) == K and "commit" in msgs[-1 - c]
    assert all(len(x[0]) == len(x[3]) == h for x in res) and s.st[0]["commit"] == res[s.st[0]["win"]][0][:c]
    assert s.elite[0] == res[s.st[0]["win"]][0] and s.st[0]["specs"][1][0] == "kept" and len(s.st[0]["specs"][1][1]) == h - c
    # crash at step 5: time cost for the rest of the lookahead + the mini-race
    s.st[0].update(specs=[("greedy",), ("offset",)], res=[([1] * h, "boot", o, [0.0] * h, h), ([2] * 5, "fail", o, [0.0] * 5, 5)])
    s._decide(0, s.st[0], lambda x: np.zeros((len(x), L * M)), 140)
    assert s.st[0]["win"] == 0 and abs(s.st[0]["score"][1] + 0.06 * (h - 5 + 140)) < 1e-9
# slide tries: off = no extra random draws; only from 400 km/h; greedy + kept always stay
fast, slow = np.array([2.0, 0.0]), np.array([1.0, 0.0])
lev = np.linspace(-127, 127, 41)
mk = lambda sl, k=8: S.Search([0], k, 30, 10, 41, 4, 0.06, np.random.default_rng(3), None, slide=sl, steer=lev)
off, on = mk(0), mk(4)
assert off._plan(0, fast) == on._plan(0, slow) and [x[0] for x in on._plan(0, fast)][-4:] == ["slide"] * 4
on = mk(14, 3)
on.elite[0] = [1] * 30
assert [x[0] for x in on._plan(0, fast)] == ["greedy", "kept", "slide"] and "slide" not in [x[0] for x in mk(4, 2)._plan(0, fast)]
# the steering corrects: a car whose sideways speed follows the steering settles near the asked angle (+ base / gain), on both sides
for side in (-1, 1):
    for kp in (40.0, 90.0):
        s, st, a, acts = mk(4), {}, 0.0, []
        for j in range(30):
            k = s._slide_act(st, (side, 2.0, kp, 30.0), np.array([2.0, 2.0 * np.tan(np.radians(a))]), j)
            assert k % 4 == 0                                                # gas held
            a += 0.004 * lev[k // 4]
        assert abs(a * side - 2.0) < 0.9, (side, kp, a)
print("test_search: all passed")
