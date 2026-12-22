"""Search while training (IQN v1, plan docs/plans/search_update.md section B). numpy + stdlib only.

Per search car: DRIVE greedy C steps -> {"branch"} -> K tries of up to H steps, {"restore"} after each -> COMMIT the
winner's first C actions ({"commit": k} then ints) -> branch again. A lap end during DRIVE/COMMIT: the car reset
itself, so that reply's obs is the new lap's first obs and the machine starts over from it.

Caller, per reply of search car i:
  1. kind = s.kind(i): "real" (normal step: collect as usual), "try" (trial step: collect into the try buffer),
     "skip" (branch / restore reply: no collect, no step count).
  2. msg = s.next(i, obs, q_row, r, done, info, qfn, end, h_mr); end = iqn.end_code(info) if done else None.
     msg is an int flat action k (send act_index(k)) or a dict; for {"commit": k} send {"commit": act_index(k)}.
  3. s.try_ended(i): True if this reply ended a try (H steps or lap end): flush the try buffer (lap end -> end code,
     else end 0 bootstrapping from obs). s.ng(i) = n-step cut flag of the action just sent.
"Car restarted" item: call s.reset(i), then next() with that item's obs and q row as a lap start.
"""
import numpy as np

C_S, MARGIN = 0.5, 0.1
KINDS = ("greedy", "kept", "offset", "slide")
SLIDE_V = 1.11           # slide tries only from 400 km/h (obs[0] = speed / 100 m/s)


class Search:
    def __init__(self, cars, tries, h, c, levels, modes, time_cost, rng, gas_p=None, slide=0,
                 steer=None):
        self.K, self.h, self.c = int(tries), int(h), int(c)
        self.levels, self.modes, self.tc, self.rng, self.gas_p = levels, modes, float(time_cost), rng, gas_p
        self.slide, self.steer = min(int(slide), self.K - 2), steer      # slide tries per branch; level -> steer value
        self.st = {i: {} for i in cars}
        self.elite = {i: None for i in cars}     # previous non-greedy winner's actions (kept-try source)
        for i in cars:
            self.reset(i)
        self.stats()

    def reset(self, i):
        self.st[i] = {"ph": "drive", "n": 0, "sent": "real", "ng": False, "ended": False}
        self.elite[i] = None

    def kind(self, i):
        return self.st[i]["sent"]

    def ng(self, i):
        return self.st[i]["ng"]

    def try_ended(self, i):
        return self.st[i]["ended"]

    def stats(self):
        out, self._s = getattr(self, "_s", None), dict.fromkeys(("branches",) + KINDS, 0) | {"gap": 0.0}
        if out and out["branches"]:
            out["gap"] /= out["branches"]
        return out

    def _send(self, st, msg, sent, ng=False):
        st["sent"], st["ng"] = sent, ng
        return msg

    def _plan(self, i, obs):
        """Try specs: (kind, kept actions or None, offset, start, length, mode)."""
        specs, el = [("greedy", None, 0, 0, 0, -1)], self.elite[i]
        if el is not None and self.K > 1:
            specs.append(("kept", el[self.c:self.h], 0, 0, 0, -1))
        r = self.rng
        while len(specs) < self.K:
            off = int(r.choice((-1, 1))) * int(r.integers(1, max(1, self.levels // 5) + 1))
            st = int(r.integers(0, max(1, self.c)))
            ln = int(r.integers(4, max(4, self.h) + 1))
            m = int(r.choice(self.modes, p=self.gas_p)) if r.random() < 0.25 else -1
            specs.append(("offset", None, off, st, ln, m))
        if self.slide > 0 and obs[0] >= SLIDE_V:         # the last tries hold a speedslide: (side, angle, gain, base steer)
            for j in range(self.K - self.slide, self.K):
                p = (int(r.choice((-1, 1))), float(r.uniform(1, 3)), float(r.choice((40, 90))), float(r.choice((30, 60))))
                specs[j] = ("slide", p, 0, 0, 0, -1)
        return specs

    def _slide_act(self, st, p, obs, j):
        """Full gas, steering that corrects towards a slide angle (degrees), like a player holding a speedslide."""
        side, want, kp, base = p
        a = side * float(np.degrees(np.arctan2(obs[1], obs[0])))         # obs[1] = sideways speed / 100
        da, st["a"] = (a - st["a"] if j else 0.0), a
        v = base
        if j > self.c // 2 or a < want:                                  # damping per 50 ms, whatever the step length
            v += kp * (want - a) - 2 * kp * da * self.c * 0.1
        return int(np.argmin(np.abs(self.steer - np.clip(side * v, -127, 127)))) * self.modes     # mode 0 = gas

    def _try_act(self, st, q_row, obs):
        spec, j = st["specs"][st["t"]], len(st["acts"])
        best = int(np.argmax(q_row))
        kind, kept, off, s0, ln, m = spec
        if kind == "slide":
            return self._slide_act(st, kept, obs, j), True
        if kind == "kept" and j < len(kept):
            return kept[j], True
        if kind == "offset" and s0 <= j < s0 + ln:
            s, bm = divmod(best, self.modes)
            return int(np.clip(s + off, 0, self.levels - 1)) * self.modes + (bm if m < 0 else m), True
        return best, False

    def _start_try(self, st, q_row, obs):
        st["acts"], st["rs"] = [], []
        k, ng = self._try_act(st, q_row, obs)
        st["acts"].append(k)
        return self._send(st, k, "try", ng)

    def _decide(self, i, st, qfn, h_mr):
        res = st["res"]
        boot = [t for t, x in enumerate(res) if x[1] == "boot"]
        q = np.asarray(qfn(np.stack([res[t][2] for t in boot]))).max(1) if boot else []
        score = []
        for t, (acts, how, _, rs, j) in enumerate(res):
            v = float(sum(rs))
            if how == "boot":
                v += float(q[boot.index(t)])
            elif how == "fail":
                v -= self.tc * ((self.h - j) + h_mr)
            score.append(v)
        w = int(np.argmax(score))
        if w and score[w] <= score[0] + MARGIN:
            w = 0
        kind = st["specs"][w][0]
        s = self._s
        s["branches"] += 1
        s[kind] += 1
        s["gap"] += score[w] - score[0]
        self.elite[i] = res[w][0] if kind != "greedy" and len(res[w][0]) >= self.h else None
        st["ph"], st["commit"], st["score"], st["win"] = "commit", res[w][0][:self.c], score, w
        return self._send(st, {"commit": st["commit"][0]}, "real")

    def next(self, i, obs, q_row, r, done, info, qfn, end, h_mr):
        st = self.st[i]
        st["ended"] = False
        sent, ph = st["sent"], st["ph"]
        if sent == "real" and done:           # lap end in DRIVE / COMMIT: obs is the new lap's first obs
            self.reset(i)
            st = self.st[i]
            ph = "drive"
        if ph == "drive":
            if st["n"] >= self.c:
                st.update(ph="tries", t=0, res=[], specs=self._plan(i, obs))
                return self._send(st, {"branch": True}, "skip")
            st["n"] += 1
            return self._send(st, int(np.argmax(q_row)), "real")
        if ph == "commit":
            st["ci"] = st.get("ci", 0) + 1
            if st["ci"] < len(st["commit"]):
                return self._send(st, int(st["commit"][st["ci"]]), "real")
            st.update(ph="tries", t=0, res=[], specs=self._plan(i, obs), ci=0)
            return self._send(st, {"branch": True}, "skip")
        # tries
        if sent == "skip":                      # branch / restore reply: obs = branch state
            if st["t"] < len(st["specs"]):
                return self._start_try(st, q_row, obs)
            return self._decide(i, st, qfn, h_mr)
        st["rs"].append(float(r))
        j = len(st["rs"])
        how = None
        if done:
            how = "boot" if end == 0 else ("fin" if end == 1 else "fail")
        elif j >= self.h:
            how = "boot"
        if how is None:
            k, ng = self._try_act(st, q_row, obs)
            st["acts"].append(k)
            return self._send(st, k, "try", ng)
        st["res"].append((st["acts"], how, obs, st["rs"], j))
        st["ended"] = True
        st["t"] += 1
        return self._send(st, {"restore": True}, "skip")
