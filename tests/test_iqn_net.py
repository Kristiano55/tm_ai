"""IQN v1 network tests (no game). Usage: python tests/test_iqn_net.py  -> PASS/FAIL per check, exit 1 on failure.
Classic net = the old IQNNet (256 wide, flat head): same parameter names, shapes and order. New v1 runs get the
512-wide net with the shared steering + throttle head (iqn_net "wide"); existing runs keep theirs."""
import json, shutil, sys, tempfile, traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="tmai_iqn_net_"))
for f in REPO.glob("*.py"):
    shutil.copy(f, TMP)
sys.path[:0] = [str(REPO / "tests"), str(TMP)]

import os  # noqa: E402
os.chdir(TMP)

import torch  # noqa: E402
import iqn  # noqa: E402

N_IN, N_ACT = 606, 164
CLASSIC_KEYS = ['ipi', 'body.0.weight', 'body.0.bias', 'body.2.weight', 'body.2.bias', 'phi.weight', 'phi.bias',
                'adv.0.weight', 'adv.0.bias', 'adv.2.weight', 'adv.2.bias', 'val.0.weight', 'val.0.bias',
                'val.2.weight', 'val.2.bias', 'norm.mean', 'norm.var', 'norm.count', 'norm.active']
IQN2_FACTORED_KEYS = CLASSIC_KEYS + ['adv_s.weight', 'adv_s.bias', 'adv_m.weight', 'adv_m.bias',
                                     'conv.0.weight', 'conv.0.bias', 'conv.2.weight', 'conv.2.bias',
                                     'conv.4.weight', 'conv.4.bias']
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


def keys_of(net):
    return list(net.state_dict().keys())


def test_classic_unchanged():
    torch.manual_seed(0)
    net = iqn.IQNNet(N_IN, N_ACT)
    assert keys_of(net) == CLASSIC_KEYS, keys_of(net)
    assert not hasattr(net, "adv_s")
    shapes = {k: tuple(v.shape) for k, v in net.state_dict().items()}
    assert shapes["body.0.weight"] == (256, N_IN) and shapes["adv.2.weight"] == (N_ACT, 256)
    assert shapes["val.2.weight"] == (1, 256) and shapes["phi.weight"] == (256, 64)
    assert tuple(iqn.make_net(None, N_IN, N_ACT).body[0].weight.shape) == (256, N_IN)
    assert keys_of(iqn.make_net(None, N_IN, N_ACT)) == CLASSIC_KEYS


def test_mlp_factored_builds_and_shapes():
    net = iqn.make_net(WIDE, N_IN, N_ACT)
    assert isinstance(net, iqn.IQNNet) and not isinstance(net, iqn.IQN2Net)
    assert tuple(net.body[0].weight.shape) == (512, N_IN)
    assert tuple(net.adv_s.weight.shape) == (41, 512) and tuple(net.adv_m.weight.shape) == (4, 512)
    out = net(torch.randn(8, N_IN), torch.rand(8, 8))
    assert tuple(out.shape) == (8, 8, N_ACT), tuple(out.shape)
    assert tuple(net.q(torch.randn(3, N_IN)).shape) == (3, N_ACT)


def test_fresh_factored_advantage_is_steer_plus_mode():
    torch.manual_seed(1)
    net = iqn.make_net(WIDE, N_IN, N_ACT)
    assert torch.count_nonzero(net.adv[2].weight) == 0 and torch.count_nonzero(net.adv[2].bias) == 0
    z = torch.randn(6, 512)
    ha = net.adv[1](net.adv[0](z))
    want = net.adv_s(ha).repeat_interleave(4, dim=1) + net.adv_m(ha).repeat(1, 41)
    assert torch.allclose(net.advantage(ha), want, atol=1e-6)
    # action k = steer * 4 + mode
    k = 4 * 7 + 2
    assert torch.allclose(net.advantage(ha)[:, k], net.adv_s(ha)[:, 7] + net.adv_m(ha)[:, 2], atol=1e-6)


def test_layout_new_run_wide_and_classic():
    tmp = Path(tempfile.mkdtemp(prefix="rd_new_"))
    cfg = {"algo": "iqn", "resume": True, "iqn_steer_levels": 21}
    got = iqn.layout_cfg(dict(cfg), tmp, quiet=True)["_iqn_net"]
    assert got == {"arch": "mlp", "hid": 512, "head": "factored", "modes": 3}, got
    got = iqn.layout_cfg(dict(cfg, iqn_gas_brake=True, iqn_net="wide"), tmp, quiet=True)["_iqn_net"]
    assert got["modes"] == 4 and got["hid"] == 512, got
    assert iqn.layout_cfg(dict(cfg, iqn_net="classic"), tmp, quiet=True)["_iqn_net"] is None


def _existing(meta, name):
    rd = Path(tempfile.mkdtemp(prefix=name))
    (rd / "latest.pt").write_bytes(b"x")
    (rd / "iqn.json").write_text(json.dumps(meta))
    return rd


def test_layout_existing_runs_keep_their_net():
    rd = _existing({"n_act": N_ACT, "levels": 41, "modes": 4}, "rd_old_")       # older v1 run: no net key
    got = iqn.layout_cfg({"algo": "iqn", "resume": True}, rd, quiet=True)
    assert got["_iqn_net"] is None, got["_iqn_net"]
    rd = _existing({"n_act": N_ACT, "levels": 41, "modes": 4, "net": WIDE}, "rd_wide_")
    got = iqn.layout_cfg({"algo": "iqn", "resume": True, "iqn_net": "classic"}, rd, quiet=True)
    assert got["_iqn_net"] == WIDE, got["_iqn_net"]
    # a saved classic net (no net key) stays classic even when the default is wide
    rd = _existing({"n_act": N_ACT, "levels": 41, "modes": 4}, "rd_cls_")
    assert iqn.layout_cfg({"algo": "iqn", "resume": True}, rd, quiet=True)["_iqn_net"] is None


def test_iqn2_state_dict_keys_unchanged():
    net = iqn.IQN2Net(100 + 2 * 32 + 1, 84, [8, 4], 100, head="factored", modes=3)
    assert keys_of(net) == IQN2_FACTORED_KEYS, keys_of(net)
    net = iqn.IQN2Net(100 + 2 * 32 + 1, 84, [8, 4], 100, head="flat", modes=3)
    assert keys_of(net) == [k for k in IQN2_FACTORED_KEYS if not k.startswith(("adv_s", "adv_m"))]
    out = net(torch.randn(2, 100 + 64 + 1), torch.rand(2, 8))
    assert tuple(out.shape) == (2, 8, 84)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            check(name, fn)
    ok = all(RESULTS)
    print("ALL PASS" if ok else f"{RESULTS.count(False)} FAILED")
    sys.exit(0 if ok else 1)
