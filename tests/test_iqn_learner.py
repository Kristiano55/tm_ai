"""IQN learner tests (no game). Usage: python tests/test_iqn_learner.py  -> PASS/FAIL per check, exit 1 on failure.
iqn_learner "classic" = the learner before the Linesight learner (byte-identical updates); "linesight" (new runs) =
RAdam, weight decay lr/50 per update, target self-loss clamp 4, LR 5e-5 until 12M (log-linear schedule)."""
import copy, json, math, shutil, subprocess, sys, tempfile, threading, traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BASE = "aa5b570"            # last commit before the Linesight learner: its learn_step is the classic reference
TMP = Path(tempfile.mkdtemp(prefix="tmai_iqn_learner_"))
for f in REPO.glob("*.py"):
    shutil.copy(f, TMP)
sys.path[:0] = [str(REPO / "tests"), str(TMP)]

import os  # noqa: E402
os.chdir(TMP)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import iqn  # noqa: E402

DIM, N_ACT, H, CAP = 40, 12, 100, 3000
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


def make_replay(mod, seed=0):
    rng = np.random.RandomState(seed)
    buf = mod.Replay(CAP, DIM)
    buf.o[:] = rng.randn(CAP, DIM).astype(np.float16)
    buf.o2[:] = rng.randn(CAP, DIM).astype(np.float16)
    buf.a[:] = rng.randint(0, N_ACT, CAP)
    buf.r[:] = (rng.randn(CAP, mod.N_STEP) * 0.1).astype(np.float32)
    buf.k[:] = rng.randint(1, mod.N_STEP + 1, CAP)
    buf.end[:] = rng.choice([0, 1, 2], CAP, p=[0.6, 0.2, 0.2]).astype(np.int8)
    buf.c[:] = rng.uniform(0.0, 0.05, CAP).astype(np.float32)
    buf.p[:] = rng.uniform(0.01, 2.0, CAP).astype(np.float32) ** mod.PER_ALPHA
    buf.n, buf.i, buf.pm[0] = CAP, 0, float(buf.p.max())
    return buf


def new_state(net, tgt, **kw):
    return {"ctr": np.zeros(4, np.int64), "cum": None, "acc": torch.zeros(2), "n": 0, "busy": 0.0,
            "pars": (list(tgt.parameters()), list(net.parameters())), "scaler": None, **kw}


def run_steps(mod, base_sd, n=8, st_extra=None, opt_cls=None):
    spec = {"arch": "mlp", "hid": 64, "head": "factored", "modes": 4}
    torch.manual_seed(123)
    np.random.seed(123)
    net, tgt = mod.make_net(spec, DIM + 1, N_ACT), mod.make_net(spec, DIM + 1, N_ACT)
    net.load_state_dict(base_sd)
    tgt.load_state_dict(base_sd)
    opt = (opt_cls or (lambda p: torch.optim.Adam(p, lr=1e-3, eps=1e-4)))(net.parameters())
    buf = make_replay(mod)
    st = new_state(net, tgt, **(st_extra or {}))
    steps, losses = 1_000_000, []
    for _ in range(n):
        losses.append(float(mod.learn_step(net, tgt, opt, buf, threading.Lock(), {}, steps, H, True, True,
                                           "minirace", True, st, "cpu")))
        steps += 1000
    return net, tgt, buf, losses, st


def base_weights():
    torch.manual_seed(1)
    spec = {"arch": "mlp", "hid": 64, "head": "factored", "modes": 4}
    return {k: v.clone() for k, v in iqn.make_net(spec, DIM + 1, N_ACT).state_dict().items()}


def t_classic_identical():
    src = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE}:iqn.py"], capture_output=True, text=True,
                         encoding="utf-8", check=True).stdout
    (TMP / "iqn_old.py").write_text(src, encoding="utf-8")
    import iqn_old
    assert not hasattr(iqn_old, "lr_at")              # really the old code
    iqn_old.PER_REFRESH, keep, iqn.PER_REFRESH = 1, iqn.PER_REFRESH, 1     # a stale table draws a little differently since per_table
    sd = base_weights()
    a = run_steps(iqn_old, sd)
    for extra in ({}, {"learner": "classic"}):
        b = run_steps(iqn, sd, st_extra=extra)
        assert np.allclose(a[3], b[3], atol=1e-5), (a[3], b[3])     # float rounding: taken / prefer (2026-12-24)
        for i in (0, 1):
            for k, v in a[i].state_dict().items():
                assert torch.allclose(v, b[i].state_dict()[k], atol=1e-4), k
        assert np.allclose(a[2].p, b[2].p, atol=1e-4) and np.allclose(a[2].pm, b[2].pm, atol=1e-4)
    iqn.PER_REFRESH = keep


class NoStep:
    """Optimizer that never moves the weights (grads count as zero): only the weight decay acts."""

    def __init__(self, params):
        self.param_groups = [{"params": list(params)}]

    def zero_grad(self):
        pass

    def step(self):
        pass


def t_weight_decay():
    sd = base_weights()
    steps0 = 1_000_000
    net, _, _, _, st = run_steps(iqn, sd, n=1, st_extra={"learner": "linesight", "sl": torch.tensor([0.01, 0.01])},
                                 opt_cls=NoStep)
    lr = iqn.lr_at("linesight", steps0)
    f = 1.0 - lr / 50
    ref = iqn.make_net({"arch": "mlp", "hid": 64, "head": "factored", "modes": 4}, DIM + 1, N_ACT)
    ref.load_state_dict(sd)
    for (k, p), q in zip(net.named_parameters(), ref.parameters()):
        assert torch.equal(p.detach(), q.detach() * f), k
    # buffers (input statistics, cos embedding constants) are not decayed
    assert torch.equal(net.ipi, ref.ipi)
    # RAdam with zero gradients does not move the weights either
    p = torch.nn.Parameter(torch.ones(5))
    o = torch.optim.RAdam([p], lr=1e-3, eps=1e-4, betas=(0.9, 0.999))
    for _ in range(10):
        p.grad = torch.zeros(5)
        o.step()
    assert torch.equal(p.detach(), torch.ones(5))


def linesight_iqn_loss(targets, outputs, tau_outputs, kappa):
    """Linesight trackmania_rl/agents/iqn.py iqn_loss, per sample, written in its own [B, n, 1] layout."""
    td = targets[:, :, None, :] - outputs[:, None, :, :]                  # [B, n_target, n_output, 1]
    loss = torch.where(td.abs() < kappa, 0.5 * td ** 2, kappa * (td.abs() - 0.5 * kappa))
    tau = tau_outputs[:, None, :, None].expand(-1, targets.shape[1], -1, -1)
    return (torch.where(td < 0, 1 - tau, tau) * loss / kappa).sum(dim=2).mean(dim=1)[:, 0]


def t_clamp_math():
    g = torch.Generator().manual_seed(5)
    sl = torch.tensor([0.01, 0.01])
    typ, typc = 0.01, 0.01
    for it in range(3):
        tz = torch.randn(16, iqn.N_Q, generator=g) * (0.001 if it == 0 else 0.5)
        tz[3] = 0.7                                                      # terminal sample: all quantiles equal
        tau2 = torch.rand(16, iqn.N_Q, generator=g)
        w = iqn.self_loss_clamp(tz, tau2, sl)
        s = torch.sqrt(linesight_iqn_loss(tz[:, :, None], tz[:, :, None], tau2, iqn.KAPPA))
        typ = 0.99 * typ + 0.01 * s.mean()
        corr = s.clamp(min=typ / 4)
        typc = 0.99 * typc + 0.01 * corr.mean()
        ref = typc / corr
        assert torch.allclose(w, ref, rtol=1e-5, atol=1e-7), (w, ref)
        assert torch.allclose(sl, torch.stack([typ, typc]), rtol=1e-6)
        assert abs(float(corr[3]) - float(typ) / 4) < 1e-9                # terminal: floor typical / 4


def t_lr_schedule():
    want = {0: 1e-3, 3e6: 5e-5, 8e6: 5e-5, 12e6: 5e-5, 13.5e6: math.sqrt(5e-5 * 1e-5), 15e6: 1e-5, 20e6: 1e-5,
            1.5e6: math.sqrt(1e-3 * 5e-5)}
    for x, v in want.items():
        got = iqn.lr_at("linesight", x)
        assert abs(got - v) <= 1e-9 * v + 1e-15, (x, got, v)
    assert iqn.lr_at("classic", 9e6) == iqn.sched(iqn.LR, 9e6) == float(np.interp(9e6, [0, 3e6, 15e6],
                                                                               [1e-3, 5e-5, 1e-5]))



def t_lr_hold():
    import config as cfgmod
    old = [(0, 1e-3), (3e6, 5e-5), (12e6, 5e-5), (15e6, 1e-5)]        # the schedule before iqn_lr_hold_m
    for x in (0, 1.5e6, 3e6, 12e6, 13.5e6, 15e6, 20e6):
        assert iqn.lr_at("linesight", x, cfgmod.DEFAULTS["iqn_lr_hold_m"]) == iqn.sched_exp(old, x), x
    assert all(abs(iqn.lr_at("linesight", x, 24) - 5e-5) < 1e-15 for x in (20e6, 24e6))   # still held
    assert abs(iqn.lr_at("linesight", 25.5e6, 24) - math.sqrt(5e-5 * 1e-5)) < 1e-15
    assert abs(iqn.lr_at("linesight", 27e6, 24) - 1e-5) < 1e-15 and iqn.lr_at("linesight", 26e6, 24) > 1e-5
    assert iqn.lr_at("classic", 20e6, 24) == iqn.lr_at("classic", 20e6)    # classic learner ignores it
    assert cfgmod.coerce(dict(cfgmod.DEFAULTS, iqn_lr_hold_m=500))["iqn_lr_hold_m"] == 100
    assert cfgmod.coerce(dict(cfgmod.DEFAULTS, iqn_lr_hold_m=1))["iqn_lr_hold_m"] == 3


def t_layout():
    import config as cfgmod
    assert cfgmod.DEFAULTS["iqn_learner"] == "linesight"
    assert cfgmod.coerce(dict(cfgmod.DEFAULTS, iqn_learner="adam"))["iqn_learner"] == "linesight"
    assert cfgmod.coerce(dict(cfgmod.DEFAULTS, iqn_learner="classic"))["iqn_learner"] == "classic"
    cfg = dict(cfgmod.DEFAULTS, algo="iqn", resume=True)
    new = TMP / "runs" / "lr_new"
    new.mkdir(parents=True)
    assert iqn.layout_cfg(cfg, new, quiet=True)["_iqn_learner"] == "linesight"
    assert iqn.layout_cfg(dict(cfg, iqn_learner="classic"), new, quiet=True)["_iqn_learner"] == "classic"
    assert iqn.layout_cfg(dict(cfg, algo="iqn2"), new, quiet=True)["_iqn_learner"] == "linesight"
    old = TMP / "runs" / "lr_old"                                         # caelid_9..12: iqn.json without "learner"
    old.mkdir(parents=True)
    (old / "iqn.json").write_text(json.dumps({"n_in": 600, "n_act": 164, "levels": 41, "modes": 4, "per": True}))
    (old / "latest.pt").write_bytes(b"x")
    assert iqn.layout_cfg(cfg, old, quiet=True)["_iqn_learner"] == "classic"
    (old / "iqn.json").write_text(json.dumps({"n_in": 600, "n_act": 164, "levels": 41, "modes": 4,
                                              "learner": "linesight"}))
    assert iqn.layout_cfg(dict(cfg, iqn_learner="classic"), old, quiet=True)["_iqn_learner"] == "linesight"


def t_snapshot():
    sd = base_weights()
    sl = torch.tensor([0.02, 0.03])
    net, tgt, _, _, st = run_steps(iqn, sd, n=3, st_extra={"learner": "linesight", "sl": sl},
                                   opt_cls=lambda p: torch.optim.RAdam(p, lr=1e-3, eps=1e-4, betas=(0.9, 0.999)))
    assert not torch.equal(st["sl"], torch.tensor([0.02, 0.03]))
    opt = torch.optim.RAdam(net.parameters(), lr=1e-3, eps=1e-4)
    snap = iqn.cpu_snap({"net": net, "tgt": tgt}, opt, st["sl"])
    assert torch.equal(snap["sl"], st["sl"]) and "sl" not in iqn.cpu_snap({"net": net}, opt)


check("classic learner = learner before the change (weights, target, priorities, losses the same)",
      t_classic_identical)
check("weight decay: params x (1 - lr/50) per update, buffers untouched", t_weight_decay)
check("self-loss clamp matches Linesight's lines (EMAs, terminal floor)", t_clamp_math)
check("Linesight LR schedule (log-linear, 5e-5 until 12M)", t_lr_schedule)
check("iqn_lr_hold_m: default = old schedule, 24 -> 1e-5 floor at 27M", t_lr_hold)
check("layout: new runs linesight, iqn.json without learner = classic", t_layout)
check("blow-up snapshot carries the self-loss EMAs", t_snapshot)
print(f"{sum(RESULTS)}/{len(RESULTS)} passed")
sys.exit(0 if all(RESULTS) else 1)
