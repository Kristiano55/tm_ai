"""IQN learner data path (caelid_13 P3): page-locked batches + priorities written one update later (CUDA).

  python tests/test_learner_speed.py

(a) same_math: from identical weights / replay, the deferred CUDA path and the old immediate path (st["defer"] False)
    given the same batch indices (uniform, and PER with forced indices) give the same losses, weights, target
    weights, priorities and pm after per_flush.
(b) per_distribution: sample_batch's PER draws on a small replay match P(i) = p_i / sum p (chi-square) and the IS
    weights are (n P(i))^-beta / max.
(c) priorities_live: during deferred learning every update's priorities land one update later, new samples added
    in between get pm, and per_flush writes the last ones.
(d) speed (CUDA, informative): old path vs deferred path, wide factored net, 300k x 621 replay, PER.
"""
import copy, sys, threading, time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import iqn  # noqa: E402
from iqn import BATCH, PER_ALPHA, PER_EPS, Replay, learn_step, per_flush, sample_batch, make_net  # noqa: E402

DIM, N_ACT, H = 621, 164, 100
SPEC = {"arch": "mlp", "hid": 512, "head": "factored", "modes": 4}
CUDA = torch.cuda.is_available()


def make_replay(cap, seed=0, dim=DIM):
    rng = np.random.RandomState(seed)
    buf = Replay(cap, dim)
    for s in range(0, cap, 50000):
        m = min(50000, cap - s)
        buf.o[s:s + m] = rng.randn(m, dim).astype(np.float16)
        buf.o2[s:s + m] = rng.randn(m, dim).astype(np.float16)
    buf.a[:] = rng.randint(0, N_ACT, cap)
    buf.r[:] = (rng.randn(cap, iqn.N_STEP) * 0.1).astype(np.float32)
    buf.k[:] = rng.randint(1, iqn.N_STEP + 1, cap)
    buf.end[:] = rng.choice([0, 1, 2], cap, p=[0.6, 0.2, 0.2]).astype(np.int8)
    buf.c[:] = rng.uniform(0.0, 0.05, cap).astype(np.float32)
    buf.p[:] = rng.uniform(0.01, 2.0, cap).astype(np.float32) ** PER_ALPHA
    buf.n, buf.i, buf.pm[0] = cap, 0, float(buf.p.max())
    return buf


def new_state(dev, net, tgt, defer, kind="classic"):
    st = {"ctr": np.zeros(4, np.int64), "cum": None, "acc": torch.zeros(2, device=dev), "n": 0, "busy": 0.0,
          "pars": (list(tgt.parameters()), list(net.parameters())), "scaler": None, "defer": defer, "learner": kind}
    if kind == "linesight":
        st["sl"] = torch.tensor([0.01, 0.01], device=dev)
    return st


def learner(dev, sd, kind="classic"):
    """Net, target and optimizer as learner_proc makes them (iqn_learner classic = Adam, linesight = RAdam)."""
    net, tgt = make_net(SPEC, DIM + 1, N_ACT).to(dev), make_net(SPEC, DIM + 1, N_ACT).to(dev)
    net.load_state_dict(sd)
    tgt.load_state_dict(sd)
    if kind == "linesight":
        return net, tgt, torch.optim.RAdam(net.parameters(), lr=1e-3, eps=1e-4, betas=(0.9, 0.999))
    return net, tgt, torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-4)


def same_math(per, kind, n=6):
    torch.manual_seed(1)
    sd = {k: v.clone() for k, v in make_net(SPEC, DIM + 1, N_ACT).state_dict().items()}
    base = make_replay(20000)
    plan = np.random.RandomState(7).randint(0, base.n, (n, BATCH))
    real = iqn.per_sample
    out = {}
    for defer in (False, True):
        calls = iter(range(n))

        def forced(p, cum, b, beta, rng):                       # same indices + IS weights for both paths (from
            idx = plan[next(calls)]                             # the start priorities: the deferred path reads p
            pr = np.maximum(base.p[idx].astype(np.float64), 1e-12) / cum[-1]   # one update older by design)
            w = (len(cum) * pr) ** (-beta)
            return idx, (w / w.max()).astype(np.float32)
        iqn.per_sample = forced
        torch.manual_seed(123)
        np.random.seed(123)
        net, tgt, opt = learner("cuda", sd, kind)
        buf = copy.deepcopy(base)
        st = new_state("cuda", net, tgt, defer, kind)
        losses = []
        for t in range(n):
            losses.append(float(learn_step(net, tgt, opt, buf, threading.Lock(), {}, 4_000_000 + t, H, per, True,
                                           "minirace", True, st, "cuda")))
        per_flush(st, buf)
        out[defer] = (losses, net.state_dict(), tgt.state_dict(), buf.p.copy(), float(buf.pm[0]))
    iqn.per_sample = real
    a, b = out[False], out[True]
    ok = a[0] == b[0] and all(torch.equal(a[1][k], b[1][k]) for k in a[1]) \
        and all(torch.equal(a[2][k], b[2][k]) for k in a[2]) and np.array_equal(a[3], b[3]) and a[4] == b[4]
    print(f"  same_math ({kind}, {'PER, forced indices' if per else 'uniform'}): losses {a[0][-1]:.6f} vs {b[0][-1]:.6f}, "
          f"weights / target / priorities / pm identical: {'ok' if ok else 'MISMATCH'}")
    return ok


def per_distribution(draws=4000):
    nb = 64
    buf = make_replay(nb, dim=8)
    buf.p[:] = np.random.RandomState(3).uniform(0.01, 3.0, nb).astype(np.float32)
    st = {"ctr": np.zeros(4, np.int64), "cum": None, "defer": True}
    cnt = np.zeros(nb)
    w_ok = True
    beta = iqn.sched(iqn.PER_BETA, 0)
    for _ in range(draws if CUDA else draws // 4):
        idx, w, *_rest = sample_batch(buf, threading.Lock(), st, True, 0, "cuda" if CUDA else "cpu")
        np.add.at(cnt, idx, 1)
        pr = buf.p[idx].astype(np.float64) / buf.p.astype(np.float64).sum()
        ref = (nb * pr) ** (-beta)
        w_ok &= np.allclose(w, ref / ref.max(), rtol=1e-5)
    exp = buf.p.astype(np.float64) / buf.p.sum() * cnt.sum()
    chi = float(((cnt - exp) ** 2 / exp).sum())
    # stratified sampling is LESS noisy than i.i.d.: chi-square well under the 99.9 % bound for 63 dof (~103)
    ok = chi < 103 and w_ok
    print(f"  per_distribution: chi-square {chi:.1f} (63 dof, bound 103), IS weights match: "
          f"{'ok' if ok else 'MISMATCH'}")
    return ok


def same_draws():
    """The block table (per_table) draws the same rows with the same weights as one running sum over all rows."""
    for n in (64, 1000, 6431, 100001):
        rng = np.random.RandomState(n)
        p = (rng.rand(n) ** 3).astype(np.float32)
        p[rng.randint(0, n, n // 10)] = 0.0                       # emptied rows are never drawn
        for s in range(20):
            idx, w = iqn.per_sample(p, iqn.per_table(p), BATCH, 0.7, np.random.RandomState(s))
            r, cum = np.random.RandomState(s), np.cumsum(p, dtype=np.float64)
            ref = np.searchsorted(cum, (np.arange(BATCH) + r.rand(BATCH)) * (cum[-1] / BATCH), side="right")
            v = (p[idx].astype(np.float64) / cum[-1] * n) ** -0.7
            if (idx != ref).sum() > 2 or not (p[idx] > 0).all() or not np.allclose(w, v / v.max(), rtol=1e-4):
                print("  same_draws: MISMATCH")
                return False
    c = iqn.per_table(p)
    p[: n // 2] = 0.0                                            # emptied after the table was made
    idx, w = iqn.per_sample(p, c, BATCH, 0.7, np.random)
    ok = bool((w[p[idx] == 0] == 0).all() and (w[p[idx] > 0] > 1e-3).all())
    print(f"  same_draws: {'ok' if ok else 'MISMATCH'}")
    return ok


def steps_on_cpu():
    """After a resume no optimizer step counter stays on the GPU."""
    net = torch.nn.Linear(3, 2)
    opt = torch.optim.RAdam(net.parameters())
    net(torch.ones(1, 3)).sum().backward()
    opt.step()
    for s in opt.state.values():
        s["step"] = s["step"].cuda()
    iqn.steps_to_cpu(opt)
    ok = all(s["step"].device.type == "cpu" and float(s["step"]) == 1 for s in opt.state.values())
    print(f"  steps_on_cpu: {'ok' if ok else 'MISMATCH'}")
    return ok


def priorities_live(n=8):
    torch.manual_seed(1)
    net, tgt, opt = learner("cuda", make_net(SPEC, DIM + 1, N_ACT).state_dict())
    buf = make_replay(5000)
    st = new_state("cuda", net, tgt, True)
    seen = []
    real = iqn.per_apply

    def spy(b, idx, h):
        seen.append((idx.copy(), h.copy()))
        real(b, idx, h)
    iqn.per_apply = spy
    ok = True
    try:
        for t in range(n):
            learn_step(net, tgt, opt, buf, threading.Lock(), {}, 4_000_000 + t, H, True, True, "minirace", True, st,
                       "cuda")
            ok &= len(seen) == t                                  # update t's priorities land after update t + 1
            j = buf.i                                            # a new sample between updates gets the current pm
            buf.add(np.zeros(DIM, np.float16), 0, [0.0], 1, np.zeros(DIM, np.float16), 0, 0.0)
            ok &= buf.p[j] == buf.pm[0]
        per_flush(st, buf)
        ok &= len(seen) == n and st.get("pend") is None
        idx, h = seen[-1]
        ref = ((h.astype(np.float64) + PER_EPS) ** PER_ALPHA).astype(np.float32)
        last = {}
        for i, v in zip(idx, ref):
            last[i] = v
        ok &= all(buf.p[i] == v for i, v in last.items())
    finally:
        iqn.per_apply = real
    print(f"  priorities_live: {n} updates, priorities one update later, new samples at pm, flush writes the last: "
          f"{'ok' if ok else 'MISMATCH'}")
    return ok


def speed(kind, rounds=4, n=60):
    torch.manual_seed(1)
    net, tgt, opt = learner("cuda", make_net(SPEC, DIM + 1, N_ACT).state_dict(), kind)
    buf = make_replay(300000)
    st = new_state("cuda", net, tgt, False, kind)
    res = {False: [], True: []}
    steps = [4_000_000]

    def run(k, defer):
        per_flush(st, buf)
        st["defer"] = defer
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(k):
            learn_step(net, tgt, opt, buf, threading.Lock(), {}, steps[0], H, True, True, "minirace", True, st, "cuda")
            if st["ctr"][2] % 20 == 0:
                iqn.flush_stats(st, np.zeros(4), threading.Lock())
            steps[0] += 1
        torch.cuda.synchronize()
        return k / (time.perf_counter() - t0)
    run(20, False)
    run(20, True)
    for _ in range(rounds):
        for d in (False, True):
            res[d].append(run(n, d))
    a, b = np.median(res[False]), np.median(res[True])
    print(f"  speed ({kind}, 300k x {DIM} replay, PER, hid 512 factored, batch {BATCH}): old path {a:.1f}/s, "
          f"deferred + page-locked {b:.1f}/s ({b / a:.2f}x)")


def main():
    torch.set_num_threads(2)
    ok = per_distribution() & same_draws()
    if CUDA:
        ok &= steps_on_cpu()
        for kind in ("classic", "linesight"):
            ok &= same_math(False, kind)
            ok &= same_math(True, kind)
        ok &= priorities_live()
        if "--no-speed" not in sys.argv:
            for kind in ("classic", "linesight"):
                speed(kind)
    else:
        print("  (no CUDA: the deferred path is CUDA only; the CPU path is the old code, see bench_learner.py)")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
