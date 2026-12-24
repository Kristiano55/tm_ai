"""The cars' own action values (npq.py) against the network, the weights they read, and one training minute on the fake game.
Usage: python tests/test_npq.py  -> PASS / FAIL per check, exit 1 on failure (~2.5 min)."""
import json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="tmai_npq_"))
for f in REPO.glob("*.py"):
    shutil.copy(f, TMP)
sys.path[:0] = [str(REPO / "tests"), str(TMP)]
os.chdir(TMP)
ENV = dict(os.environ, PYTHONPATH=str(REPO / "tests"), OMP_NUM_THREADS="1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import iqn, npq  # noqa: E402

torch.set_num_threads(1)
OK = []


def check(name, cond, extra=""):
    OK.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + (f"  ({extra})" if extra else ""), flush=True)


def flat_of(net):
    flat = np.empty(iqn.flat_size(net), np.float32)
    iqn.sd_to_flat(net.state_dict(), flat)
    return flat


def make(spec, n_in, n_act, active, seed=0):
    """A network with trained-looking weights and input statistics, and its NumPy twin."""
    torch.manual_seed(seed)
    net = iqn.make_net(spec, n_in, n_act).eval()
    torch.nn.init.normal_(net.adv[2].weight, std=0.03)        # the joint part starts at 0
    if active:
        x = torch.randn(500, n_in) * torch.rand(n_in) * 3 + torch.randn(n_in)
        x[:, ::7] = 0.0                                       # inputs that never vary: the 0.1 floor
        net.norm.update(x)
    m = iqn.cars_net(net, "-", iqn.ACT_GRID, 1.0)
    q = npq.NpQ(m["layout"], m["k"], m["canon"], m["tau"])
    q.load(flat_of(net))
    return net, q


def central(net, obs):
    with torch.no_grad():
        return iqn._act_q(net, torch.from_numpy(iqn.with_tau(obs, 1.0)), 0.0, "grid8").numpy()


# 1. the same numbers as the network
rng = np.random.default_rng(0)
WIDE = {"arch": "mlp", "hid": 512, "modes": 4}
CANON = dict(WIDE, head="factored", canon=[True, True, True])
D = len(iqn.T.mirror_inputs(True, True, True)[0])
for name, spec, n_act in (("factored", dict(WIDE, head="factored"), 164), ("flat 512", dict(WIDE, head="flat"), 164),
                          ("classic 256", None, 63), ("factored canon", CANON, 164), ("flat canon", dict(CANON, head="flat"), 164)):
    for active in (True, False):
        net, q = make(spec, D + 1, n_act, active)
        obs = (rng.standard_normal((300, D)) * rng.choice((0.3, 1, 8), (300, 1))).astype(np.float32)
        a, b = central(net, obs), np.stack([q(o) for o in obs])
        off = np.abs((a - a.mean(1, keepdims=True)) - (b - b.mean(1, keepdims=True))).max() / max(1.0, np.abs(a).max())
        top = np.sort(a, 1)
        same = (a.argmax(1) == b.argmax(1)) | (top[:, -1] - top[:, -2] < 1e-4)
        flips = net.flipped(torch.from_numpy(iqn.with_tau(obs, 1.0))).float().mean().item() if net.canon else None
        check(f"{name}, input statistics {'on' if active else 'off'}: same values", off < 1e-4 and same.all() and b.dtype == np.float32
              and (flips is None or 0.2 < flips < 0.8), f"largest difference {off:.1e}, spread {a.std(1).mean():.2f}, flipped {flips}")

# 2. choose(): the cars' values give the same picks and use up the same random numbers
net, q = make(CANON, D + 1, 164, True)
iqn.NM[0] = 4
B, res = 6, []
obss = rng.standard_normal((400, B, D)).astype(np.float32)
obss[:, :, 0], obss[:, :, 10:14] = 0.5, 1                     # fast, wheels on the ground: slide tries can start
greedy, risk = [i == 1 for i in range(B)], [i == 2 for i in range(B)]
for own in (False, True):
    r = np.random.default_rng(7)
    br, sl = iqn.Bursts(B, np.random.default_rng(8), 0.5), iqn.Slides(B, np.random.default_rng(9), 0.5)
    acts, rnd, ng, gaps = [], [], [], []
    for t, o in enumerate(obss):
        qs = [None if (i == 3 and t % 5 == 0) or i == 2 else q(o[i]) for i in range(B)] if own else None   # some without
        acts.append(iqn.choose(net, o, 0.15, 0.1, r, greedy=greedy, rnd=rnd, risk=risk, ng=ng, tau_mode="grid8", gaps=gaps,
                               bursts=br, rows=list(range(B)), slides=sl, q=qs))
        if t % 40 == 39:
            [sl.end(i) for i in range(B)]
    res.append((np.stack(acts), rnd, ng, gaps, r.random(), br.rng.random(), sl.rng.random()))
c, o = res
check("choose() with the cars' values: same picks, flags and random numbers", (c[0] == o[0]).all() and c[1] == o[1] and c[2] == o[2]
      and np.allclose(c[3], o[3], atol=1e-4) and c[4:] == o[4:] and 0 < sum(c[2]) < len(c[2]), f"{sum(c[1])} random of {len(c[1])}")

# 3. the weights segment
seg = npq.Weights(1000)
car = npq.Weights(1000, seg.shm.name)
check("nothing before the first write", car.read(0) is None)
seg.write(np.full(1000, 3.0, np.float32))
v, w = car.read(0)
check("complete weights are read once", v == 2 and (w == 3).all() and car.read(v) is None)
seg.ver[0] += 1
check("refused while the main process writes", car.read(v) is None)
seg.ver[0] += 1


class Torn:                                                    # the main process writes during the copy
    def copy(self):
        seg.write(np.zeros(1000, np.float32))
        return np.zeros(1000, np.float32)


real, car.w = car.w, Torn()
check("a torn copy is refused", car.read(v) is None)
car.w = real
check("... and read at the next try", car.read(v)[0] == int(seg.ver[0]))
big = npq.Weights(1_300_000)
kid = subprocess.Popen([sys.executable, "-c", f"import npq, numpy as np\ns = npq.Weights(1_300_000, {big.shm.name!r})\n"
                        "for k in range(1500): s.write(np.full(1_300_000, k, np.float32))"], cwd=TMP, env=ENV)
seen, n, torn = 0, 0, 0
while kid.poll() is None:
    got = big.read(seen)
    if got:
        seen, n, torn = got[0], n + 1, torn + (got[1].min() != got[1].max())
check("another process writing all the time: every copy is whole", n > 20 and not torn and kid.returncode == 0, f"{n} copies")
for s in (car, seg, big):
    s.close()

# 4. no torch in a car
code = "import sys, npq, cars; assert not {'torch', 'stable_baselines3'} & set(sys.modules)"
check("npq + cars load without torch", subprocess.run([sys.executable, "-c", code], cwd=TMP, env=ENV).returncode == 0)

# 5. a training minute: 2 normal cars + 1 search car; a normal car hangs once and is replaced. In the main process every
# value a car sends is compared with the network's own for the same observation, until the learner changes the weights
hang = TMP / "hang"
(TMP / "go.py").write_text('''
if __name__ == "__main__":
    import atexit, json, runpy, sys
    import numpy as np, torch
    import iqn, search
    got, first, real, nxt, nets = [0, 0, 0, 0], [None], iqn.choose, search.Search.next, [None]

    def step(self, i, obs, q_row, *a):                          # search cars: the values their next action is picked from
        net = nets[0]
        if net is not None and q_row is not None and net.body[0].weight[0, 0].item() == first[0]:
            with torch.no_grad():
                c = iqn._act_q(net, torch.from_numpy(iqn.with_tau(obs[None], 1.0)), 0.0, "grid8").numpy()[0]
            got[2] += 1
            got[3] += int(np.abs(c - q_row).max() > 1e-4)
        return nxt(self, i, obs, q_row, *a)

    def choose(net, obs, *a, q=None, **k):
        nets[0] = net
        v = net.body[0].weight[0, 0].item()
        first[0] = v if first[0] is None else first[0]
        js = [i for i, x in enumerate(q or []) if x is not None]
        if js and v == first[0]:
            with torch.no_grad():
                c = iqn._act_q(net, torch.from_numpy(iqn.with_tau(obs[js], 1.0)), 0.0, "grid8").numpy()
            got[0] += len(js)
            got[1] += int((np.abs(c - np.stack([q[i] for i in js])).max(1) > 1e-4).sum())
        return real(net, obs, *a, q=q, **k)

    iqn.choose, search.Search.next = choose, step
    atexit.register(lambda: open("compared.json", "w").write(json.dumps(got)))
    sys.argv = ["tm_ai.py", "train"]
    runpy.run_path("tm_ai.py", run_name="__main__")
''')
(TMP / "config.json").write_text(json.dumps({
    "map": "x", "run": "t", "algo": "iqn", "envs": 3, "iqn_search_cars": 1, "test_every_laps": 3, "time_limit_min": 1,
    "iqn_buffer": 20000, "iqn_risk_laps": 0.0}))
p = subprocess.Popen([sys.executable, "-u", "go.py"], cwd=TMP, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                     env=dict(ENV, TMAI_IQN_WARMUP="3000", TMAI_PROF_S="10", TMAI_CAR_DEADLINE="4", TICKGYM_FAKE_HANG=str(hang),
                              TICKGYM_FAKE_MS="1"))
out, gone = "", []
for line in p.stdout:
    out += line
    if "Training started" in line or ("did not answer" in line and "Car 3" in line):       # again when it hit the search car
        hang.write_text("")
    if "did not answer" in line:
        gone.append(line)
code = p.wait()
ev = [json.loads(x) for x in (TMP / "runs/t/events.jsonl").read_text().splitlines()]
prof = [e for e in ev if e["k"] == "prof"]
own = [e["own"] for e in prof]
check("training: no errors", code == 0 and not any(x in out for x in ("Traceback", "Error", "can't read")), out[-1500:] if code else "")
check("training: a normal car was replaced", any("Car 1 " in x or "Car 2 " in x for x in gone), f"{len(gone)} replaced")
check("training: the picks use the cars' own values, also after the replacement", len(own) >= 3 and own[-1] >= 95,
      f"% per 10 s: {own}")
n, bad, ns, bads = json.loads((TMP / "compared.json").read_text())
check("training: a car's values are those of the observation it sent", n > 500 and not bad, f"{n} compared, {bad} different")
check("training: a search car's values too", ns > 500 and not bads, f"{ns} compared, {bads} different")
check("training: the values stay out of the log", not any("q" in e for e in ev) and sum(e["k"] == "lap" for e in ev) > 5)
line = [x for x in out.splitlines() if "steering values themselves" in x]
print(line[-1] if line else "no profile line")
sys.exit(0 if all(OK) else 1)
