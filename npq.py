"""
The IQN network's action values in a car's own process (numpy + stdlib: cars never load torch). The main process has one
thread for all cars and most of its time went into this, so each car sends the values of its new observation along
(info["q"]). Which action is driven (random actions, bursts, slides, risk laps) is still decided in the main process.
NpQ must stay the same maths as IQNNet.prefer + ObsNorm: tests/test_npq.py compares them.
"""
import time
from multiprocessing import shared_memory

import numpy as np


def attach(name):
    try:
        return shared_memory.SharedMemory(name=name, track=False)            # Python 3.13+
    except TypeError:
        # Python <= 3.12: attaching registers the name with the resource tracker that spawn children SHARE with the
        # main process (a set, so it's a no-op). Unregistering here removed the main process's entry and its
        # unlink() later made the tracker print "KeyError: '/psm_...'" tracebacks. The owner unlinks once.
        return shared_memory.SharedMemory(name=name)


class Weights:
    """The driving network's weights for the cars: [int64 version][float32 weights]. Only the main process writes; the version
    is odd while it does, so a car sees when its copy is torn and nobody waits for a lock. The main process keeps it open for
    the whole run: Windows deletes it with the last handle."""

    def __init__(self, n, name=None):
        self.owner = name is None
        self.shm = shared_memory.SharedMemory(create=True, size=8 + 4 * n) if self.owner else attach(name)
        self.ver = np.ndarray((1,), np.int64, self.shm.buf)
        self.w = np.ndarray((n,), np.float32, self.shm.buf, 8)
        if self.owner:
            self.ver[0] = 0                          # nothing written yet

    def write(self, flat):
        self.ver[0] += 1
        self.w[:] = flat
        self.ver[0] += 1

    def read(self, seen):
        """(version, weights) when there is a complete version other than `seen`, else None."""
        v = int(self.ver[0])
        if v == seen or v & 1:
            return None
        flat = self.w.copy()
        return (v, flat) if int(self.ver[0]) == v else None

    def __del__(self):                               # the views first: shared memory with views on it can't be closed
        self.ver = self.w = None

    def close(self):
        self.ver = self.w = None
        self.shm.close()
        if self.owner:
            self.shm.unlink()


def lrelu(x):
    return np.maximum(x, 0.01 * x)


class NpQ:
    """IQNNet.prefer(x, k fixed outcome levels) for one observation. layout: (state_dict key, shape, offset) in the flat
    weights; canon: None or the network's (perm, sign, cols, act); tau: the time-left input."""

    def __init__(self, layout, k, canon=None, tau=1.0):
        self.layout, self.k, self.canon, self.tau = layout, k, canon, np.float32(tau)

    def load(self, flat):
        w = {n: flat[i:i + int(np.prod(s))].reshape(s) for n, s, i in self.layout}
        self.b1, self.b2, self.a1 = ((w[n + ".weight"], w[n + ".bias"]) for n in ("body.0", "body.2", "adv.0"))
        A, b = w["adv.2.weight"], w["adv.2.bias"]
        if "adv_s.weight" in w:                      # shared steering + throttle head: one matrix, same sum
            s, m = w["adv_s.weight"], w["adv_m.weight"]
            A = A + np.repeat(s, len(m), 0) + np.tile(m, (len(s), 1))
            b = b + np.repeat(w["adv_s.bias"], len(m)) + np.tile(w["adv_m.bias"], len(s))
        self.a2 = A, b
        self.norm = None                             # like ObsNorm: raw inputs until its first update
        if float(w["norm.active"]) > 0:
            self.norm = w["norm.mean"], 1 / np.maximum(np.sqrt(w["norm.var"]), np.float32(0.1))
        taus = (np.arange(self.k, dtype=np.float32) + 0.5) / self.k
        self.e = lrelu(np.cos(taus[:, None] * w["ipi"]) @ w["phi.weight"].T + w["phi.bias"])

    def __call__(self, obs):
        x = np.append(obs, self.tau)
        flip = False
        if self.canon:
            perm, sign, cols, act = self.canon
            flip = x[cols].sum() < 0
            if flip:
                x = x[perm] * sign
        if self.norm:
            x = np.clip((x - self.norm[0]) * self.norm[1], -5, 5)
        for W, b in (self.b1, self.b2):
            x = lrelu(W @ x + b)
        q = self.a2[0] @ lrelu((x * self.e) @ self.a1[0].T + self.a1[1]).mean(0) + self.a2[1]
        return q[act] if flip else q


class CarNet:
    """The car's side: takes new weights at most once per second (~3 ms)."""

    def __init__(self, name, n, **net):
        self.seg, self.net, self.seen, self.t = Weights(n, name), NpQ(**net), 0, -1e9

    def __call__(self, obs):
        """The values of every action, None before the first weights."""
        if time.perf_counter() - self.t > 1.0:
            new = self.seg.read(self.seen)           # torn or being written: again at the next step
            if new:
                self.seen, self.t = new[0], time.perf_counter()
                self.net.load(new[1])
        return self.net(obs) if self.seen else None
