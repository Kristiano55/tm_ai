"""GPU load check (gpuinfo.py, no game needed for the parsers). Usage: python tests/test_gpuinfo.py
PASS/FAIL per check, exit 1 on failure; the live nvidia-smi call is printed (not pass/fail)."""
import shutil, sys, tempfile, traceback
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="tmai_gpu_"))
for f in REPO.glob("*.py"):
    shutil.copy(f, TMP)
sys.path.insert(0, str(TMP))
import gpuinfo as g  # noqa: E402
import iqn  # noqa: E402  (imports torch; only used for _gap)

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


PLAIN = r"""
+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI        PID   Type   Process name                              GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A           28228    C+G   ...gos\Trackmania\Trackmania.exe      N/A      |
|    0   N/A  N/A           30328    C+G   ...s\AppData\Local\TICK\TICK.exe      N/A      |
|    0   N/A  N/A            7780    G     ...ord\app-1.0.9271\Discord.exe       N/A      |
+-----------------------------------------------------------------------------------------+
"""
COMPUTE = "C:\\Windows\\explorer.exe\nC:\\Jogos\\Trackmania\\Trackmania.exe\n"


def t_parse_util():
    assert g.parse_util("42\n") == 42
    assert g.parse_util("7\n93\n") == 93          # two GPUs: the busiest
    assert g.parse_util("[N/A]\n") is None
    assert g.parse_util("") is None and g.parse_util(None) is None


def t_parse_procs():
    names = g.parse_procs(COMPUTE, PLAIN)
    assert "Trackmania.exe" in names, names
    assert names.count("Trackmania.exe") == 1, names      # plain table row is the same process: no duplicate
    assert "TICK.exe" in names and "Discord.exe" in names, names
    assert "explorer.exe" in names
    assert g.parse_procs("", "") == []
    assert g.game_on_gpu(names) == ["Trackmania.exe"], g.game_on_gpu(names)
    assert g.game_on_gpu(["chrome.exe"]) == []


def t_note():
    assert g.gpu_note(10, ["Trackmania.exe"]) is None           # below 20 %: no warning
    n = g.gpu_note(45, ["Trackmania.exe"])
    assert n.startswith("Warning: another program is using 45 % of the GPU (Trackmania.exe)"), n
    assert "Close the game" in n
    assert "another program" in g.gpu_note(30, ["chrome.exe"])
    assert "PPO runs on the CPU" in g.gpu_note(30, [], "PPO runs on the CPU, so it should not slow down")


def t_missing_nvidia_smi():
    g._cache.update(t=0.0, v=None)
    with mock.patch("gpuinfo.shutil.which", return_value=None), \
            mock.patch("gpuinfo.subprocess.run", side_effect=FileNotFoundError("nvidia-smi")):
        assert g.other_gpu_load() is None
    g._cache.update(t=0.0, v=None)
    with mock.patch("gpuinfo.subprocess.run", side_effect=__import__("subprocess").TimeoutExpired("nvidia-smi", 5)):
        assert g.other_gpu_load() is None                  # timeout never raises
    g._cache.update(t=0.0, v=None)


def t_cache():
    g._cache.update(t=0.0, v=None)
    with mock.patch("gpuinfo._smi", side_effect=lambda a: "30\n" if a and "utilization.gpu" in a[0] else "") as m:
        assert g.other_gpu_load() == (30, [])
        n = m.call_count
        assert g.other_gpu_load() == (30, [])
        assert m.call_count == n                           # second call inside 60 s: cached
    g._cache.update(t=0.0, v=None)


def t_gap():
    import numpy as np
    assert abs(iqn._gap(np.array([0.1, 0.5, 0.4])) - 0.1) < 1e-9
    assert abs(iqn._gap(np.array([1.0, 1.0])) - 0.0) < 1e-12
    s = iqn.gap_note([0.0003, 0.0001, 0.0002, 0.0010])
    assert s.startswith(" Action gaps (best vs 2nd): median 0.0003"), s


def t_live():
    g._cache.update(t=0.0, v=None)
    v = g.other_gpu_load()
    print(f"live other_gpu_load(): util={v[0] if v else None}%, processes={len(v[1]) if v else 0}, "
          f"games={g.game_on_gpu(v[1]) if v else []}")


if __name__ == "__main__":
    for name, fn in [("parse utilisation", t_parse_util), ("parse process names", t_parse_procs),
                     ("warning text", t_note), ("nvidia-smi missing or timing out -> None", t_missing_nvidia_smi),
                     ("60 s cache", t_cache), ("action gap gauge", t_gap), ("live call", t_live)]:
        check(name, fn)
    print("ALL PASS" if all(RESULTS) else "SOME FAILED")
    sys.exit(0 if all(RESULTS) else 1)
