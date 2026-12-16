"""Second material page (surf_more, new runs only). No game needed.
Usage: PYTHONPATH=tests python tests/test_surf_more.py -> PASS/FAIL per check, exit 1 on failure.
The first material page is pre-filled with 16 ids, so the fake's asphalt (16) and dirt (6) are "other" there."""
import json, os, shutil, sys, tempfile
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="tmai_surf2_"))
for f in REPO.glob("*.py"):
    shutil.copy(f, TMP)
os.chdir(TMP)
sys.path[:0] = [str(REPO / "tests"), str(TMP)]
(TMP / "config.json").write_text(json.dumps({"map": "x", "run": "t", "envs": 1}))
(TMP / "runs").mkdir()
FULL = {str(100 + k): k for k in range(16)}                     # page 1 full, like Kris's runs/_materials.json
(TMP / "runs" / "_materials.json").write_text(json.dumps({"material": FULL, "gameplay": {}}))

import numpy as np  # noqa: E402
import config as cfgmod  # noqa: E402
import tm_ai as T  # noqa: E402

FAILS = []
K = T.N_SURF + 1


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f" ({extra})"))
    if not ok:
        FAILS.append(name)


def make_cfg(name, **extra):
    cfg = cfgmod.coerce(dict(cfgmod.DEFAULTS, map="x", run=name, envs=1, algo="ppo"))
    cfg.update(extra)
    return cfg


def rundir(cfg):
    rd = cfgmod.run_dir(cfg)
    rd.mkdir(parents=True, exist_ok=True)
    return rd


def main():
    check("setting surf_more defaults to on", cfgmod.DEFAULTS.get("surf_more") is True)
    # (1) obs: page off = byte-identical to an env without the key; page on = same obs + 238 inputs after N_BASE
    ca, cb, cc = make_cfg("a"), make_cfg("b", _surf2=False), make_cfg("c", _surf2=True)
    ea, eb, ec = (T.TMEnv(c, rundir(c)) for c in (ca, cb, cc))
    oa, ob, oc = ea.reset(seed=1)[0], eb.reset(seed=1)[0], ec.reset(seed=1)[0]
    act = np.array([0.2, 0.0], dtype=np.float32)
    for _ in range(5):
        oa, ob, oc = (e.step(act)[0] for e in (ea, eb, ec))
    n0 = T.TMEnv.N_BASE
    check("off: obs byte-identical to an env without the key", np.array_equal(oa, ob) and not ea.surf2)
    check("on: obs 238 longer", len(oc) == len(oa) + T.N_SURF2 and ec.N_BASE == n0 + T.N_SURF2, (len(oc), len(oa)))
    rest = np.concatenate([oc[:n0], oc[n0 + T.N_SURF2:]])
    check("on: old blocks (incl. the first material page) unchanged", np.array_equal(rest, oa))
    c1 = T.TMEnv.DIFF_COL + 1                                      # first material page: 4 wheels x 17
    w1 = oa[c1:c1 + 4 * K].reshape(4, K)
    check("first page: asphalt still reads 'other' (slot 16)", np.all(w1[:, T.N_SURF] == 1) and w1.sum() == 4, w1)
    page = oc[n0:n0 + T.N_SURF2].reshape(14, K)
    s2 = T.surface_slot("material2", 16)
    check("second page: wheels on asphalt = their own slot", s2 < T.N_SURF and np.all(page[:4, s2] == 1)
          and page[:4].sum() == 4, page[:4])
    check("second page: rays ahead see asphalt", page[4:].sum() > 0 and page[4:, T.N_SURF].sum() == 0)
    # (2) vocabulary: page 1 untouched, page 2 stored under its own key; ids with a page-1 slot stay 0 on page 2
    d = json.loads((TMP / "runs" / "_materials.json").read_text())
    check("_materials.json: first page's 16 slots untouched, later ids 'other' as before",
          all(d["material"][k] == v for k, v in FULL.items())
          and all(v == T.N_SURF for k, v in d["material"].items() if k not in FULL), d["material"])
    check("_materials.json: material2 holds the new ids", "16" in d.get("material2", {}), d.get("material2"))
    check("id with a first-page slot: all zero on page 2", not T.onehot_ids("material2", [100]).any())
    for sid in range(1000, 1020):                                  # fill page 2: ids beyond 32 -> its 'other'
        T.surface_slot("material2", sid)
    row = T.onehot_ids("material2", [5000])
    check("id beyond both pages: page 2 'other'", row[T.N_SURF] == 1 and row.sum() == 1)
    check("rows with no hit stay zero", not T.onehot_ids("material2", [16], [False]).any())
    # (3) fit_layout: all 8 combos
    for rec in (0, 1):
        for s in (0, 1):
            for dep in (0, 1):
                n = n0 + rec * T.N_RECALL + s * T.N_SURF2 + dep * T.N_DEPTH + 41 + T.N_PRIV
                c = T.fit_layout({}, SimpleNamespace(observation_space=SimpleNamespace(shape=(n,))))
                check(f"fit_layout recall={rec} surf2={s} depth={dep}",
                      (c["_recall"], c["_surf2"], c["depth_view"]) == (bool(rec), bool(s), bool(dep)), c)
    # (4) per-run flag: new runs take the setting (default on), runs with a model keep levels.json / iqn.json
    P = T
    d = TMP / "runs" / "flag"
    d.mkdir()
    check("PPO new run: setting decides (default on)", P.run_recall({}, d, "surf_more", True) is True
          and P.run_recall({"surf_more": False}, d, "surf_more", True) is False)
    (d / "latest.zip").write_text("x")
    (d / "levels.json").write_text(json.dumps({"recall": False}))
    check("PPO old run (no key): stays off", P.run_recall({"surf_more": True}, d, "surf_more", True) is False)
    (d / "levels.json").write_text(json.dumps({"surf_more": True}))
    check("PPO run with it: stays on", P.run_recall({"surf_more": False}, d, "surf_more", True) is True)
    check("PPO resume off = new run", P.run_recall({"surf_more": True, "resume": False}, d, "surf_more", True))
    import iqn
    di = TMP / "runs" / "iqnflag"
    di.mkdir()
    check("IQN new run: on", iqn.layout_cfg({"algo": "iqn", "resume": True}, di, quiet=True)["_surf2"] is True)
    check("IQN v2 never", iqn.layout_cfg({"algo": "iqn2", "resume": True}, di, quiet=True)["_surf2"] is False)
    (di / "latest.pt").write_text("x")
    (di / "iqn.json").write_text(json.dumps({"n_act": 63}))
    check("IQN old run (no key): stays off",
          iqn.layout_cfg({"algo": "iqn", "surf_more": True, "resume": True}, di, quiet=True)["_surf2"] is False)
    # (5) PPO conversion to the new layout: page-2 weights start at 0 = identical actions whatever page 2 says
    old = T.make_model(ea, fresh=True)
    op = old.policy                                                # same kwargs as migrate()
    new = T.make_model(ec, steer_t=getattr(op, "steer_t", None), steer_hard=getattr(op, "steer_hard", None))
    T.transfer_policy(old, new, T.STEER_LEVELS[ca["steer_mode"]], T.STEER_LEVELS[ca["steer_mode"]], n0, n0 + T.N_SURF2)
    rng, same = np.random.default_rng(0), True
    for _ in range(30):
        o = (oa + rng.normal(0, 0.3, oa.shape)).astype(np.float32)
        o2 = np.concatenate([o[:n0], rng.random(T.N_SURF2).astype(np.float32), o[n0:]])
        same = same and np.allclose(old.predict(o, deterministic=True)[0], new.predict(o2, deterministic=True)[0])
    check("converted PPO model: same actions with random page-2 inputs", same)
    # (6) packs refuse runs with the second page (smallest option; the pack format has no page 2)
    import packs
    pr = TMP / "runs" / "packrun"
    pr.mkdir()
    new.save(str(pr / "latest.zip"))
    (pr / "levels.json").write_text(json.dumps({"obs_base": n0 + T.N_SURF2, "surf_more": True}))
    try:
        packs.export_pack(make_cfg("packrun"), "packrun", TMP / "out")
        refused = ""
    except SystemExit as e:
        refused = str(e)
    check("packs refuse surf_more runs", "surf_more" in refused, refused)
    for e in (ea, eb, ec):
        e.close()
    print("ALL PASSED" if not FAILS else f"FAILED: {FAILS}")
    os.chdir(REPO)
    shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
