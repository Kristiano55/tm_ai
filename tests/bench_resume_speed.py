"""Learner speed after a resume, on the real GPU (training stopped): python tests/bench_resume_speed.py <AI folder> [seconds]
Loads latest.pt like the learner does and learns from made-up driving (nothing is saved): the optimizer's step counters
on the GPU (as torch loads them) against on the CPU (iqn.steps_to_cpu), with a memory of 2M rows for the sampling table."""
import copy
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import iqn  # noqa: E402

rd, secs = Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 15.0
dev = "cuda" if torch.cuda.is_available() else "cpu"
meta, d = json.loads((rd / "iqn.json").read_text()), torch.load(rd / "latest.pt", map_location=dev)
dim, rows = meta["n_in"] - 1, 2_000_000
rng = np.random.default_rng(0)
some = rng.normal(size=(20000, dim)).astype(np.float16)


class Rows:                                          # 2M rows that share 20,000 observations
    shape = (rows, dim)

    def take(self, idx, axis=0, out=None):
        return np.take(some, idx % len(some), axis=0, out=out)

    __getitem__ = take


class Buf:
    o = o2 = Rows()
    n, pm = rows, np.ones(1, np.float32)
    a, k, end = rng.integers(0, meta["n_act"], rows), np.full(rows, 3), np.zeros(rows, np.int8)
    r, c = np.full((rows, 3), 0.05, np.float32), np.full(rows, 0.06, np.float32)
    p = rng.random(rows).astype(np.float32)

    def sample_raw(self, b, idx):
        return some[idx % len(some)], self.a[idx], self.r[idx], self.k[idx], some[(idx + 1) % len(some)], self.end[idx], self.c[idx]


buf, iqn.Seen = Buf(), Rows                                      # sample_batch reads these with take(), like the real memory
cfg = {"ticks_per_step": 5, "_sched_x": meta.get("sched_x", 1)}
for name, fix in (("step counters on the GPU", False), ("on the CPU", True)) * 2:
    net, tgt = (iqn.make_net(meta["net"], meta["n_in"], meta["n_act"]).to(dev) for _ in range(2))
    iqn.load_net(net, d["net"]), iqn.load_net(tgt, d["tgt"])
    opt = torch.optim.RAdam(net.parameters(), lr=1e-3, eps=1e-4, betas=(0.9, 0.999))
    opt.load_state_dict(copy.deepcopy(d["opt"]))
    if fix:
        iqn.steps_to_cpu(opt)
    st = {"ctr": np.zeros(4, np.int64), "cum": None, "acc": torch.zeros(2, device=dev), "n": 0, "busy": 0.0, "wp": 0.03,
          "pars": (list(tgt.parameters()), list(net.parameters())), "learner": "linesight", "sl": torch.tensor([0.01, 0.01], device=dev)}
    lock, n, t0 = threading.Lock(), 0, None
    while t0 is None or time.perf_counter() - t0 < secs:
        iqn.learn_step(net, tgt, opt, buf, lock, cfg, d["steps"], 100, True, True, "minirace", True, st, dev)
        n += 1
        if n == 30:
            st["acc"].tolist()
            t0, n0 = time.perf_counter(), n
    loss = st["acc"].tolist()[0] / n
    print(f"{name:26s} {(n - n0) / (time.perf_counter() - t0):6.1f} updates/s  (mean loss {loss:.3f})", flush=True)
