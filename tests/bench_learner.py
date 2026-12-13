"""IQN learner update: equality with the original loop body + speed (updates/s).

  python tests/bench_learner.py

(a) EQUALITY (CPU, fixed seeds): 5 updates with the original loop body (reference_update, copied from the learner
    before the split) and 5 with iqn.learn_step, from identical weights / optimizer / replay. Losses, final network and
    target weights and the PER priorities must match (rtol 1e-5).
(b) SPEED: 200 updates after 20 warm-up, reference vs learn_step, CPU and CUDA (if available), hid 256 and 512.
"""
import copy, sys, threading, time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import iqn  # noqa: E402
from iqn import (BATCH, IQNNet, N_Q, KAPPA, PER_ALPHA, PER_EPS, PER_REFRESH, NORM_EVERY, PER_BETA, LR,  # noqa: E402
                 sched, per_sample, gamma_at, sample_tau, nstep_target, boot_z, Replay, learn_step, flush_stats)
import torch.nn as nn  # noqa: E402

DIM, N_ACT, H = 606, 164, 140
CAP = 50000
HORIZON, TL_LS = "minirace", True


def make_replay(seed=0):
    """Random but valid replay: k in 1..3, end codes 0/1/2, rewards, time costs, priorities."""
    rng = np.random.RandomState(seed)
    buf = Replay(CAP, DIM)
    buf.o[:] = rng.randn(CAP, DIM).astype(np.float16)
    buf.o2[:] = rng.randn(CAP, DIM).astype(np.float16)
    buf.a[:] = rng.randint(0, N_ACT, CAP)
    buf.r[:] = (rng.randn(CAP, iqn.N_STEP) * 0.1).astype(np.float32)
    buf.k[:] = rng.randint(1, iqn.N_STEP + 1, CAP)
    buf.end[:] = rng.choice([0, 1, 2], CAP, p=[0.6, 0.2, 0.2]).astype(np.int8)
    buf.c[:] = rng.uniform(0.0, 0.05, CAP).astype(np.float32)
    buf.p[:] = rng.uniform(0.01, 2.0, CAP).astype(np.float32) ** PER_ALPHA
    buf.n, buf.i, buf.pm[0] = CAP, 0, float(buf.p.max())
    return buf


def reference_update(net, tgt, opt, buf, steps, state, dev, per=True, norm_on=True):
    """The loop body of learner_proc before the split (437df17), unchanged except for the state dict."""
    ctr, cfg = state["ctr"], state["cfg"]
    b0 = time.perf_counter()
    gamma = gamma_at(cfg, steps)
    idx = isw = None
    if per:
        nb = buf.n
        if state["cum"] is None or ctr[2] % PER_REFRESH == 0 or len(state["cum"]) != nb:
            state["cum"] = np.cumsum(buf.p[:nb], dtype=np.float64)
        idx, w = per_sample(buf.p, state["cum"], BATCH, sched(PER_BETA, steps), np.random)
        isw = torch.from_numpy(w).to(dev)
    o, ac, r, k, o2, end, c = buf.sample(BATCH, idx)
    tau = sample_tau(H, BATCH, TL_LS)
    R, boot, gk, left2 = nstep_target(r, k, end, c, tau, gamma, H, HORIZON)
    x = torch.from_numpy(np.concatenate([o, (tau / H)[:, None]], 1).astype(np.float32)).to(dev)
    x2 = torch.from_numpy(np.concatenate([o2, (left2 / H)[:, None]], 1).astype(np.float32)).to(dev)
    for g in opt.param_groups:
        g["lr"] = sched(LR, steps)
    with torch.no_grad():
        z2 = boot_z(net, tgt, x2)
        tgt_z = (torch.from_numpy(R.astype(np.float32)).to(dev)[:, None]
                 + torch.from_numpy(gk.astype(np.float32)).to(dev)[:, None] * z2)
    taus = torch.rand(BATCH, N_Q, device=dev)
    z = net(x, taus).gather(2, torch.from_numpy(ac).to(dev)[:, None, None].expand(-1, N_Q, 1)).squeeze(2)
    td = tgt_z[:, None, :] - z[:, :, None]
    hub = torch.where(td.abs() <= KAPPA, 0.5 * td ** 2 / KAPPA, td.abs() - 0.5 * KAPPA)
    sample_loss = ((taus[:, :, None] - (td.detach() < 0).float()).abs() * hub).sum(1).mean(1)
    loss = (sample_loss * isw).mean() if isw is not None else sample_loss.mean()
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 30.0)
    opt.step()
    if per:
        pn = (td.detach().abs().mean((1, 2)).cpu().numpy().astype(np.float64) + PER_EPS) ** PER_ALPHA
        buf.p[idx] = pn.astype(np.float32)
        buf.pm[0] = max(0.999 * float(buf.pm[0]), float(pn.max()))   # pm decay (caelid_12), as learn_step
    if norm_on and ctr[2] % NORM_EVERY == 0:
        net.norm.update(net.norm_part(x))
        tgt.norm.load_state_dict(net.norm.state_dict())
    ctr[1] += BATCH
    ctr[2] += 1
    if ctr[2] % 4 == 0:
        with torch.no_grad():
            for p, pt in zip(net.parameters(), tgt.parameters()):
                pt.mul_(0.98).add_(p, alpha=0.02)
    state["busy"] += time.perf_counter() - b0
    return loss.detach()


def new_state(dev, cfg, net, tgt, amp=False):
    return {"ctr": np.zeros(4, np.int64), "cum": None, "acc": torch.zeros(2, device=dev), "n": 0, "busy": 0.0,
            "cfg": cfg, "pars": (list(tgt.parameters()), list(net.parameters())),
            "scaler": torch.amp.GradScaler("cuda") if amp else None}


def make_learner(hid, dev, base_sd, spec=None):
    if spec:                                   # the run's real net (make_net), e.g. the wide factored head
        net, tgt = iqn.make_net(spec, DIM + 1, N_ACT).to(dev), iqn.make_net(spec, DIM + 1, N_ACT).to(dev)
    else:
        net = IQNNet(DIM + 1, N_ACT, hid=hid).to(dev)
        tgt = IQNNet(DIM + 1, N_ACT, hid=hid).to(dev)
    net.load_state_dict(base_sd)
    tgt.load_state_dict(base_sd)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-4)
    return net, tgt, opt


def equality(hid=256, n=5):
    dev = "cpu"
    torch.manual_seed(1)
    base_sd = {k: v.clone() for k, v in IQNNet(DIM + 1, N_ACT, hid=hid).state_dict().items()}
    base_buf = make_replay(0)
    cfg = {}
    out = {}
    for name in ("ref", "new"):
        torch.manual_seed(123)
        np.random.seed(123)
        net, tgt, opt = make_learner(hid, dev, base_sd)
        buf = copy.deepcopy(base_buf)
        st = new_state(dev, cfg, net, tgt)
        losses = []
        steps = 1_000_000
        stats, lock = np.zeros(4), threading.Lock()
        for _ in range(n):
            if name == "ref":
                losses.append(float(reference_update(net, tgt, opt, buf, steps, st, dev)))
            else:
                losses.append(float(learn_step(net, tgt, opt, buf, threading.Lock(), cfg, steps, H, True, True,
                                               HORIZON, TL_LS, st, dev)))
                flush_stats(st, stats, lock)
            steps += 1000
        out[name] = dict(losses=np.array(losses), net=net.state_dict(), tgt=tgt.state_dict(), p=buf.p.copy(),
                         pm=buf.pm.copy())
    ok = True
    for key in ("losses",):
        a, b = out["ref"][key], out["new"][key]
        good = np.allclose(a, b, rtol=1e-5, atol=1e-7)
        ok &= good
        print(f"  {key:8s} max rel diff {np.max(np.abs(a - b) / np.maximum(np.abs(a), 1e-9)):.2e}  "
              f"{'ok' if good else 'MISMATCH'}")
    for key in ("net", "tgt"):
        worst = 0.0
        for k in out["ref"][key]:
            a = out["ref"][key][k].double().numpy()
            b = out["new"][key][k].double().numpy()
            if a.size:
                worst = max(worst, float(np.max(np.abs(a - b) / np.maximum(np.abs(a), 1e-6))))
        good = worst <= 1e-5
        ok &= good
        print(f"  {key:8s} weights max rel diff {worst:.2e}  {'ok' if good else 'MISMATCH'}")
    pa, pb = out["ref"]["p"], out["new"]["p"]
    rel = float(np.max(np.abs(pa - pb) / np.maximum(np.abs(pa), 1e-9)))
    good = rel <= 1e-5 and np.allclose(out["ref"]["pm"], out["new"]["pm"], rtol=1e-5)
    ok &= good
    print(f"  priority max rel diff {rel:.2e}  {'ok' if good else 'MISMATCH'}")
    return ok


def cuda_amp(hid, n=50):
    """fp32 vs mixed precision (iqn_amp) from identical weights, replay and seeds: mean loss over n updates."""
    spec = {"arch": "mlp", "hid": hid, "head": "factored", "modes": 4}
    torch.manual_seed(1)
    base_sd = {k: v.clone() for k, v in iqn.make_net(spec, DIM + 1, N_ACT).state_dict().items()}
    base_buf = make_replay(0)
    res = {}
    for amp in (False, True):
        torch.manual_seed(123)
        np.random.seed(123)
        net, tgt, opt = make_learner(hid, "cuda", base_sd, spec)
        buf = copy.deepcopy(base_buf)
        st = new_state("cuda", {}, net, tgt, amp)
        losses, steps = [], 1_000_000
        for _ in range(n):
            losses.append(float(learn_step(net, tgt, opt, buf, threading.Lock(), {}, steps, H, True, True,
                                           HORIZON, TL_LS, st, "cuda")))
            steps += 1000
        torch.cuda.synchronize()
        res[amp] = np.array(losses)
    a, b = res[False].mean(), res[True].mean()
    rel = abs(a - b) / max(abs(a), 1e-9)
    ok = rel <= 0.05 and np.isfinite(res[True]).all()
    print(f"  hid {hid}: mean loss fp32 {a:.5f}  amp {b:.5f}  diff {100 * rel:.2f} %  {'ok' if ok else 'MISMATCH'}")
    return ok


def speed(hid, dev, which, warm=20, n=200, amp=False, spec=None):
    torch.manual_seed(1)
    base = iqn.make_net(spec, DIM + 1, N_ACT) if spec else IQNNet(DIM + 1, N_ACT, hid=hid)
    base_sd = {k: v.clone() for k, v in base.state_dict().items()}
    buf = make_replay(0)
    net, tgt, opt = make_learner(hid, dev, base_sd, spec)
    cfg = {}
    st = new_state(dev, cfg, net, tgt, amp)
    stats, lock = np.zeros(4), threading.Lock()
    steps = 1_000_000
    for i in range(warm + n):
        if i == warm:
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
        if which == "ref":
            reference_update(net, tgt, opt, buf, steps, st, dev)
        else:
            learn_step(net, tgt, opt, buf, lock, cfg, steps, H, True, True, HORIZON, TL_LS, st, dev)
            if (i + 1) % 20 == 0:
                flush_stats(st, stats, lock)
        steps += 1
    if dev == "cuda":
        torch.cuda.synchronize()
    if which == "new":
        flush_stats(st, stats, lock)
    return n / (time.perf_counter() - t0)


def main():
    torch.set_num_threads(2)            # as the learner process (2 torch threads)
    print("EQUALITY (CPU, 5 updates, PER + input stats + minirace horizon + time-left oversampling)")
    ok = equality(256, 5)
    print("PASS" if ok else "FAIL")
    print()
    cuda = torch.cuda.is_available()
    if cuda:
        print("CUDA fp32 vs mixed precision (50 updates, same start; factored head, make_net spec)")
        for hid in (256, 512):
            ok &= cuda_amp(hid, 50)
        print("PASS" if ok else "FAIL")
        print()
    print(f"SPEED (updates/s, {200} after {20} warm-up, batch {BATCH})")
    rows = []
    for hid in (256, 512):
        rows.append((hid, "cpu", speed(hid, "cpu", "ref"), speed(hid, "cpu", "new")))
    print(f"  {'hid':>4} {'device':>6} {'original':>10} {'learn_step':>11} {'speedup':>8}")
    for hid, dev, r0, r1 in rows:
        print(f"  {hid:>4} {dev:>6} {r0:>10.1f} {r1:>11.1f} {r1 / r0:>7.2f}x")
    if cuda:
        print()
        print("SPEED on CUDA (learn_step, factored head as in make_net)")
        print(f"  {'hid':>4} {'fp32':>10} {'amp':>10} {'speedup':>8}")
        for hid in (256, 512):
            spec = {"arch": "mlp", "hid": hid, "head": "factored", "modes": 4}
            f0 = speed(hid, "cuda", "new", spec=spec)
            f1 = speed(hid, "cuda", "new", amp=True, spec=spec)
            print(f"  {hid:>4} {f0:>10.1f} {f1:>10.1f} {f1 / f0:>7.2f}x")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
