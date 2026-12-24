"""IQN action-pick outcome levels (no game). Usage: python tests/test_iqn_act.py -> PASS/FAIL per check, exit 1 on failure.
Driving picks use 8 fixed outcome levels (iqn_act_taus "grid8", default) instead of 32 random ones ("random32").
The learner still uses random taus. Timings are printed (not pass/fail)."""
import shutil, sys, tempfile, time, traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="tmai_iqn_act_"))
for f in REPO.glob("*.py"):
    shutil.copy(f, TMP)
sys.path[:0] = [str(REPO / "tests"), str(TMP)]

import os  # noqa: E402
os.chdir(TMP)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import iqn  # noqa: E402

N_IN, N_ACT = 607, 164   # obs + time left, wide net layout (as in the timing spec)
WIDE = {"arch": "mlp", "hid": 512, "head": "factored", "modes": 4}
RESULTS = []


def check(name, fn):
    try:
        fn()
        RESULTS.append(True)
        print(f"PASS {name}")
    except Exception:
        RESULTS.append(False)
        print(f"FAIL {name}")
        traceback.print_exc()


def net_and_x(spec=WIDE, n_in=N_IN, n_act=N_ACT, batch=8, seed=0):
    torch.manual_seed(seed)
    net = iqn.make_net(spec, n_in, n_act).eval()
    x = torch.randn(batch, n_in)
    return net, x


def test_grid_deterministic_and_mean_of_midpoints():
    net, x = net_and_x()
    with torch.no_grad():
        a = net.q(x, k=8, grid=True)
        b = net.q(x, k=8, grid=True)
        assert torch.equal(a, b), "grid q differs between two calls"
        taus = (torch.arange(8, dtype=torch.float32) + 0.5) / 8
        ref = net(x, taus.unsqueeze(0).expand(x.shape[0], 8)).mean(1)
        assert torch.allclose(a, ref, atol=1e-6), (a - ref).abs().max()
        lo = iqn.RISK_LO
        c = net.q(x, k=8, lo=lo, grid=True)
        taus_lo = lo + (1 - lo) * (torch.arange(8, dtype=torch.float32) + 0.5) / 8
        ref_lo = net(x, taus_lo.unsqueeze(0).expand(x.shape[0], 8)).mean(1)
        assert torch.allclose(c, ref_lo, atol=1e-6)


def test_random32_unchanged():
    net, x = net_and_x()
    torch.manual_seed(123)
    got = net.q(x)
    torch.manual_seed(123)
    old = net(x, 0.0 + 1.0 * torch.rand(x.shape[0], iqn.K_Q)).mean(1)   # the old formula, lo = 0
    assert torch.equal(got, old)
    torch.manual_seed(7)
    got_lo = net.q(x, lo=iqn.RISK_LO)
    torch.manual_seed(7)
    old_lo = net(x, iqn.RISK_LO + (1 - iqn.RISK_LO) * torch.rand(x.shape[0], iqn.K_Q)).mean(1)
    assert torch.equal(got_lo, old_lo)
    assert iqn.K_Q == 32


def test_mode_from_cfg():
    assert iqn.act_tau_mode({}) == "grid8"
    assert iqn.act_tau_mode({"iqn_act_taus": "grid8"}) == "grid8"
    assert iqn.act_tau_mode({"iqn_act_taus": "random32"}) == "random32"


def test_choose_greedy_is_grid_argmax():
    net, x = net_and_x(batch=6)
    obs = x[:, :-1].numpy().astype(np.float32)   # choose() appends the time-left input itself
    rng = np.random.default_rng(0)
    out = iqn.choose(net, obs, 0.0, 0.0, rng, greedy=[True] * 6, tau_mode="grid8")
    with torch.no_grad():
        q = net.q(x, k=iqn.ACT_GRID, grid=True).numpy()
    assert np.array_equal(out, q.argmax(1)), (out, q.argmax(1))
    risk = [True, False, True, False, False, True]
    out_r = iqn.choose(net, obs, 0.0, 0.0, rng, greedy=[True] * 6, risk=risk, tau_mode="grid8")
    with torch.no_grad():
        q_r = net.q(x, k=iqn.ACT_GRID, grid=True).numpy()
        q_lo = net.q(x, k=iqn.ACT_GRID, lo=iqn.RISK_LO, grid=True).numpy()
    exp = q_r.argmax(1)
    for i in (0, 2, 5):
        exp[i] = q_lo[i].argmax()
    assert np.array_equal(out_r, exp), (out_r, exp)


def test_short_ways_give_the_same_numbers():
    """prefer = forward without the state's value, taken = forward at one action (also its gradient)."""
    for spec in (None, WIDE):
        net, x = net_and_x(spec, batch=64)
        torch.nn.init.normal_(net.adv[2].weight, std=0.02)
        taus, ac = torch.rand(64, 8), torch.randint(0, N_ACT, (64,))
        q, p = net(x, taus).mean(1), net.prefer(x, taus)
        d = q - p
        assert (d - d.mean(1, keepdim=True)).abs().max() < 1e-5 and torch.equal(q.argmax(1), p.argmax(1))
        want, got = net(x, taus).gather(2, ac[:, None, None].expand(-1, 8, 1)).squeeze(2), net.taken(x, taus, ac)
        assert torch.allclose(want, got, atol=1e-5), (want - got).abs().max()
        g = [torch.autograd.grad((y ** 2).sum(), list(net.parameters())) for y in (want, got)]
        assert all(torch.allclose(a, b, atol=1e-3, rtol=1e-3) for a, b in zip(*g)), max((a - b).abs().max() for a, b in zip(*g))


def timing(label, fn, n=200):
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    ms = (time.perf_counter() - t0) / n * 1000
    print(f"  timing {label}: {ms:.3f} ms per call")
    return ms


def test_timing_printed():
    torch.set_num_threads(1)
    for name, spec, n_in in (("classic 256", None, 607), ("wide 512", WIDE, N_IN)):
        net, x = net_and_x(spec, n_in=n_in, batch=8)
        with torch.no_grad():
            timing(f"{name} random32 q(batch 8)", lambda: net.q(x))
            timing(f"{name} grid8 q(batch 8)", lambda: net.q(x, k=iqn.ACT_GRID, grid=True))
            timing(f"{name} grid8 picks (batch 8)", lambda: iqn._act_q(net, x, 0.0, 'grid8'))
            timing(f"{name} grid8 picks (batch 2)", lambda: iqn._act_q(net, x[:2], 0.0, 'grid8'))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            check(name, fn)
    ok = all(RESULTS)
    print("ALL PASS" if ok else f"{RESULTS.count(False)} FAILED")
    sys.exit(0 if ok else 1)
