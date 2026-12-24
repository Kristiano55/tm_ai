"""
The IQN network's action values in a car's own process (numpy + stdlib: cars never load torch). The main process has one
thread for all cars and most of its time went into this, so each car sends the values of its new observation along
(info["q"]). Which action is driven (random actions, bursts, slides, risk laps) is still decided in the main process.
NpQ must stay the same maths as IQNNet.prefer + ObsNorm: tests/test_npq.py compares them.
"""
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
    """The driving network's weights for the cars: [int64 version][weights][weights]. Only the main process writes, always
    into the block the cars are not reading; then the version says which one is new. All cars read the same memory, no
    copies of their own: seven times 5.5 MB is more than the processor's cache. The main process keeps it open for the whole
    run: Windows deletes it with the last handle."""

    def __init__(self, n, name=None):
        self.owner = name is None
        self.shm = shared_memory.SharedMemory(create=True, size=64 + 8 * n) if self.owner else attach(name)
        self.ver = np.ndarray((1,), np.int64, self.shm.buf)
        self.w = [np.ndarray((n,), np.float32, self.shm.buf, 64 + 4 * n * k) for k in (0, 1)]
        if self.owner:
            self.ver[0] = 0                          # nothing written yet

    def write(self, flat):
        v = int(self.ver[0]) + 1
        self.w[v % 2][:] = flat
        self.ver[0] = v

    def read(self, seen):
        """(version, weights) when there is a newer version than `seen`, else None. The weights stay whole until the
        version after the next one is being written (~0.5 s): use the newest at every step."""
        v = int(self.ver[0])
        return None if v == seen else (v, self.w[v % 2])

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
        self.heads = [(w[n + ".weight"], w[n + ".bias"]) for n in ("adv.2", "adv_s", "adv_m") if n + ".weight" in w]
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
        h = lrelu((x * self.e) @ self.a1[0].T + self.a1[1]).mean(0)
        q, *sm = (W @ h + b for W, b in self.heads)
        if sm:                                       # shared steering + throttle head
            q = q + (sm[0][:, None] + sm[1]).ravel()
        return q[act] if flip else q


class CarNet:
    """The car's side: always the newest weights."""

    def __init__(self, name, n, **net):
        self.seg, self.net, self.seen = Weights(n, name), NpQ(**net), 0

    def __call__(self, obs):
        """The values of every action, None before the first weights."""
        new = self.seg.read(self.seen)
        if new:
            self.seen = new[0]
            self.net.load(new[1])
        return self.net(obs) if self.seen else None
