"""Plateau kick tests (no game). Usage: python tests/test_kick.py [--fast]  -> PASS/FAIL per check, exit 1 on failure.
1) KickWatch trigger rules with fake times, 2) kick_net (shrink-and-perturb) on the classic, wide factored and IQN v2
nets, 3) a short fake IQN training where a KICK file is dropped in the run folder (skipped with --fast)."""
import json, os, shutil, subprocess, sys, tempfile, threading, time, traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="tmai_kick_"))
for f in REPO.glob("*.py"):
    shutil.copy(f, TMP)
sys.path[:0] = [str(REPO / "tests"), str(TMP)]
os.chdir(TMP)

import torch  # noqa: E402
import iqn  # noqa: E402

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


M = 60.0


def feed(w, t0, t1, med, steps=6_000_000, every=20.0):
    """Laps every `every` s with lap times around `med`; check() each minute. Returns the kicks [(t, m, best)]."""
    out, t, nxt = [], t0, t0
    while t < t1:
        w.add(med + (0.02 if int(t / every) % 2 else -0.02), t)
        if t >= nxt:
            nxt += M
            k = w.check(steps, t)
            if k:
                out.append((t, *k))
        t += every
    return out


def t_watch():
    # off
    w = iqn.KickWatch(0, 0.0)
    assert feed(w, 0, 300 * M, 45.0) == []
    # no kick before 5M steps
    w = iqn.KickWatch(45, 0.0)
    assert feed(w, 0, 200 * M, 45.0, steps=4_999_999) == []
    # too few laps (one per minute = 20 in 20 min < 30)
    w = iqn.KickWatch(45, 0.0)
    assert feed(w, 0, 200 * M, 45.0, every=60.0) == []
    # median improving by 0.05 s every 20 min: no kick
    w = iqn.KickWatch(45, 0.0)
    ks = []
    for i in range(12):
        ks += feed(w, i * 20 * M, (i + 1) * 20 * M, 46.0 - 0.06 * i)
    assert ks == [], ks
    # flat: first median at ~20 min (needs 30 laps in 20 min: 3/min -> 10 min), kick 45 min after the clock started
    w = iqn.KickWatch(45, 0.0)
    ks = feed(w, 0, 300 * M, 45.0)
    assert ks, "no kick on a flat median"
    first = ks[0][0]
    assert 45 * M <= first <= 57 * M, first / M
    assert abs(ks[0][1] - 45.0) < 0.05 and abs(ks[0][2] - 45.0) < 0.05, ks[0]
    # not twice within 60 min, and the clock restarts: next kick needs 60 min (gap) here, >= 45 min flat anyway
    gaps = [b[0] - a[0] for a, b in zip(ks, ks[1:])]
    assert gaps and all(g >= 60 * M for g in gaps), [g / M for g in gaps]
    # clock reset after a kick: with a 90 min window the next kick is >= 90 min later (not at the 60 min gap)
    w = iqn.KickWatch(90, 0.0)
    ks = feed(w, 0, 400 * M, 45.0)
    gaps = [b[0] - a[0] for a, b in zip(ks, ks[1:])]
    assert len(ks) >= 2 and all(g >= 90 * M for g in gaps), [g / M for g in gaps]
    # a small creep (< 0.05 s per step) does not restart the clock, an improvement after the kick does
    w = iqn.KickWatch(45, 0.0)
    ks = []
    for i in range(4):
        ks += feed(w, i * 15 * M, (i + 1) * 15 * M, 45.0 - 0.01 * i)
    assert ks, "a 0.01 s creep must not count as an improvement"
    # once the median gets slower than the best, best stays the lowest one seen
    w = iqn.KickWatch(45, 0.0)
    feed(w, 0, 25 * M, 44.9)
    ks = feed(w, 25 * M, 120 * M, 45.3)
    assert ks and abs(ks[0][2] - 44.9) < 0.05 and abs(ks[0][1] - 45.3) < 0.05, ks


def kick_case(name, spec, n_in, n_act):
    torch.manual_seed(0)
    net = iqn.make_net(spec, n_in, n_act)
    with torch.no_grad():                                # trained-looking weights + real normaliser stats
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        net.norm.update(torch.randn(500, net.norm.mean.shape[0]) * 3 + 1)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    fresh = iqn.make_net(spec, n_in, n_act)
    fsd = fresh.state_dict()
    x = torch.randn(64, n_in)
    with torch.no_grad():
        q0 = net.q(x, grid=True)
    iqn.kick_net(net, fresh)
    with torch.no_grad():
        q1 = net.q(x, grid=True)
    last = {id(p) for m in iqn.kick_last_layers(net) for p in m.parameters()}
    names = {n for n, p in net.named_parameters() if id(p) in last}
    pars = dict(net.named_parameters())
    for k, v in net.state_dict().items():
        if k not in pars:                                # buffers: exactly unchanged
            assert torch.equal(v, before[k]), k
            continue
        frac = 0.01 if k not in names else 1 - 0.99 * 0.8   # last layers: 1 % then 20 % = 20.8 % toward fresh
        exp = before[k] * (1 - frac) + fsd[k] * frac
        assert torch.allclose(v, exp, atol=1e-6), (k, (v - exp).abs().max())
    assert names, "no last layers found"
    dq = (q1 - q0).abs().mean().item()
    scale = q0.abs().mean().item()
    print(f"   {name}: last layers {sorted(names)}; mean |dq| {dq:.4f} (mean |q| {scale:.4f})")
    assert dq < 0.5 * scale + 0.05, (dq, scale)


def t_kick_nets():
    kick_case("classic 256 flat", None, 606, 84)
    kick_case("wide 512 factored", {"arch": "mlp", "hid": 512, "head": "factored", "modes": 4}, 606, 164)
    nf = 100
    kick_case("IQN v2 factored", {"arch": "iqn2", "cam": [32, 8], "n_float": nf, "head": "factored", "modes": 4},
              nf + 2 * 32 * 8 + 1, 84)


def t_fake_training():
    work = Path(tempfile.mkdtemp(prefix="tmai_kick_run_"))
    for f in REPO.glob("*.py"):
        shutil.copy(f, work)
    (work / "config.json").write_text(json.dumps({"map": "x", "run": "t", "envs": 2, "algo": "iqn",
                                                  "test_every_laps": 3, "time_limit_min": 2}))
    env = dict(os.environ, PYTHONPATH=str(REPO / "tests"), TMAI_IQN_WARMUP="3000", PYTHONIOENCODING="utf-8")
    p = subprocess.Popen([sys.executable, "-u", "tm_ai.py", "train"], cwd=work, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    lines, t_kick = [], {}

    def reader():
        for ln in p.stdout:
            lines.append(ln.rstrip())

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    run = work / "runs" / "t"
    t0 = time.time()
    while time.time() - t0 < 300 and p.poll() is None:
        if not t_kick and any("Training started" in ln for ln in lines) and time.time() - t0 > 40:
            (run / "KICK").write_text("{}")
            t_kick["t"] = time.time()
        time.sleep(1)
    p.wait(timeout=120)
    th.join(timeout=10)
    out = "\n".join(lines)
    assert t_kick, "training never started:\n" + out[-3000:]
    assert "plateau kick applied" in out, out[-3000:]
    assert not (run / "KICK").exists(), "KICK file not removed"
    assert "time limit reached" in out, out[-3000:]
    ev = [json.loads(x) for x in (run / "events.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    after = [e for e in ev if e.get("k") == "lap" and e["t"] > t_kick["t"] + 5]
    assert len(after) > 5, f"only {len(after)} laps after the kick"
    ups = [e["u"] for e in ev if e.get("k") == "upd" and e["t"] > t_kick["t"] + 5]
    assert ups and ups[-1] > 0, "learner did not keep learning"
    print(f"   kick applied; {len(after)} laps and {ups[-1]} updates after it")


check("KickWatch trigger rules", t_watch)
check("kick_net moves 1 % (last layers 20 %), buffers kept", t_kick_nets)
if "--fast" not in sys.argv:
    check("fake IQN training: KICK file applied, training continues", t_fake_training)
print(f"{sum(RESULTS)}/{len(RESULTS)} passed")
sys.exit(0 if all(RESULTS) else 1)
