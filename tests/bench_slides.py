"""Real-game check of the slide tries (iqn.Slides), no training: does holding the brake + steering beat the network's own
driving? Run in a copy of the program folder. Usage: python tests/bench_slides.py <part of the map's file name> [places 30] [tries 12]
From places along a no-random lap of latest.pt, <tries> slide tries and as many held steering offsets (what search tries
do), each followed by the network's own driving, scored by the reward 1.5 / 3 / 7 s later minus the network's own.
Writes slides_<map>.json."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[0] = str(Path(__file__).resolve().parent.parent)     # not tests/: the fake game lives there
import config as cfgmod  # noqa: E402
import iqn  # noqa: E402
import tm_ai as T  # noqa: E402

AT = (30, 60, 140)                                            # steps: 1.5 / 3 / 7 s at 50 ms


def main(name, places=30, tries=12):
    cfg = cfgmod.load()
    run = cfgmod.run_dir(cfg)
    e = next(x for x in cfg["map_pool"] if name.lower() in x["map"].lower())
    cfg, net, steps = iqn.load_driver(cfg, run)
    c = cfgmod.map_cfg(cfg, e)
    iqn.NM[0] = nm = int(cfg.get("_iqn_modes") or 3)
    env = T.TMEnv(c, run / "maps" / c["_slug"], shorten=False, role="slide check")
    rng, n_act = np.random.default_rng(0), env.nvec[0] * nm
    slides, offs = iqn.Slides(1, rng, 1.0), iqn.Bursts(1, rng, 1.0)
    offs.n_act = n_act
    cost = float(env.W["w_time"]) * env.tf

    def best(o):
        return int(iqn.choose(net, o[None], 0.0, 0.0, rng, tau_mode=iqn.act_tau_mode(cfg),
                              tau_frac=iqn.act_frac(cfg, steps))[0])

    def drive(o, plan=(), burst=False):
        """-> rewards after AT steps (a crash costs time until then), biggest slide angle."""
        out, tot, ang, n, done, info = [], 0.0, 0.0, 0, False, {}
        for n in range(1, AT[-1] + 1):
            if not done:
                k = plan[n - 1] if n <= len(plan) else best(o)
                if burst and offs.left[0] > 0:
                    k = offs.step(0, k)
                o, r, term, trunc, info = env.step(iqn.act_index(k))
                done = term or trunc
                tot += r
                if sum(o[10:14]) >= 3:
                    ang = max(ang, float(np.degrees(np.arctan2(abs(o[1]), abs(o[3]) + 1e-6))))
            elif not info.get("finished"):
                tot -= cost
            if n in AT:
                out.append(round(tot, 3))
        return out, round(ang, 1)

    o, _ = env.reset()
    env.trial, lap, done = True, 0, False
    while not done:                                           # how long the lap is
        o, _, term, trunc, _ = env.step(iqn.act_index(best(o)))
        done, lap = term or trunc, lap + 1
    o, _ = env.reset()
    env.trial, rows, n, nxt, done = True, [], 0, 10, False
    while not done:
        if n >= nxt and o[0] > slides.MIN_V and sum(o[10:14]) >= 3:
            nxt = n + max(1, lap // places)
            env.branch_save()
            base = drive(o)
            for j in range(2 * tries):
                o1 = env.branch_restore()
                if j < tries:
                    p = slides.plan(best(o1), n_act)
                    acts, tag = drive(o1, p), ["slide", p[0] // nm, p[0] % nm, sum(k % nm == p[0] % nm for k in p), len(p)]
                else:
                    offs.start(0, n_act // nm)
                    tag = ["offset", offs.off[0], offs.mode[0], offs.left[0], offs.left[0]]
                    acts = drive(o1, burst=True)
                    offs.end(0)
                rows.append({"n": n, "s": round(float(env._branch[1]["_s"])), "kmh": round(float(o1[0]) * 360), "own": base[0],
                             "own_ang": base[1], "try": tag, "gain": [round(a - b, 3) for a, b in zip(acts[0], base[0])],
                             "ang": acts[1]})
            o = env.branch_restore()
            Path(f"slides_{name}.json").write_text(json.dumps(rows))
        o, _, term, trunc, _ = env.step(iqn.act_index(best(o)))
        done, n = term or trunc, n + 1
    env.close()
    for kind in ("slide", "offset"):
        rs = [r for r in rows if r["try"][0] == kind]
        by = {}
        for r in rs:
            by.setdefault(r["n"], []).append(r["gain"])
        for h, t in enumerate(("1.5", "3", "7")):
            g = np.array([r["gain"][h] for r in rs] or [0.0])
            top = [max(x[h] for x in v) for v in by.values()] or [0.0]
            print(f"{name} {kind:6s} {t:>3s} s: {len(rs)} tries from {len(by)} places, {np.mean(g > 0.1):.1%} better by > 0.1, "
                  f"places with one {np.mean(np.array(top) > 0.1):.0%}, mean gain of a place's best {np.mean(top):+.2f}")


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:4]))
