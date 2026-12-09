"""ab --set: argument parsing, run names and table/JSON shape, without training (run_trial is replaced)."""
import json, os, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfgmod  # noqa: E402
import cli  # noqa: E402


def check_parse():
    assert cli.parse_set("w_progress=0.05") == ("w_progress", 0.05)
    assert cli.parse_set("iqn_per=false") == ("iqn_per", False)
    assert cli.parse_set("iqn_rewards=settings") == ("iqn_rewards", "settings")
    for bad in ("nosuchkey=1", "w_progress", ""):
        try:
            cli.parse_set(bad)
        except SystemExit as e:
            assert "unknown setting" in str(e) or "unknown" in str(e), e
        else:
            raise AssertionError(f"accepted {bad!r}")


def check_runs():
    tmp = Path(tempfile.mkdtemp())
    old_root, old_trial = cfgmod.ROOT, cli.run_trial
    names = []

    def fake_trial(base, name, over, secs, ddir, cfg_name):
        names.append((name, dict(over)))
        rd = tmp / "runs" / name
        rd.mkdir(parents=True, exist_ok=True)
        return rd, dict(base, **over)

    cfgmod.ROOT = tmp
    cli.run_trial = fake_trial
    try:
        cfg = cfgmod.coerce(dict(cfgmod.DEFAULTS, algo="iqn2"))
        cli.ab_set(cfg, ["x.map|pb.txt"], 1.0, "w_progress", 0.07, 2)
    finally:
        cfgmod.ROOT, cli.run_trial = old_root, old_trial
    got = [n for n, _ in names]
    assert got == ["ab_base_0_s0", "ab_base_0_s1", "ab_set_0_s0", "ab_set_0_s1"], got
    assert names[0][1] == {} and names[2][1] == {"w_progress": 0.07}, names
    reps = sorted((tmp / "runs" / "_ab").glob("ab_*.json"))
    assert len(reps) == 1
    rep = json.loads(reps[0].read_text(encoding="utf-8"))
    assert rep["setting"] == {"w_progress": 0.07} and rep["seeds"] == 2
    for arm in ("base", "set"):
        r = rep["maps"]["x.map"][arm]
        assert len(r["per_seed"]) == 2 and len(r["mean"]) == 3


if __name__ == "__main__":
    check_parse()
    check_runs()
    print("test_ab_set: OK")
