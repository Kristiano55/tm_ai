"""iqn_nstep: the setting is clamped, sizes the replay, and a 7-step sample pays all 7 rewards.
Run: python tests/test_nstep.py"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

import config  # noqa: E402
import iqn  # noqa: E402

assert config.coerce({})["iqn_nstep"] == 3 and iqn.N_STEP == 3
assert config.coerce({"iqn_nstep": 99})["iqn_nstep"] == 10 and config.coerce({"iqn_nstep": 0})["iqn_nstep"] == 1

small = iqn.replay_bytes(100, 4)
iqn.set_nstep({"iqn_nstep": 7})
assert iqn.replay_bytes(100, 4) == small + 100 * 4 * 4
buf = iqn.Replay(8, 4)
buf.add(np.zeros(4), 1, [1.0] * 7, 7, np.ones(4), 0, 0.0)
buf.add(np.zeros(4), 1, [1.0] * 2, 2, np.ones(4), 0, 0.0)          # cut early by a random action
_, _, r, k, _, end, c = buf.sample(2, np.array([0, 1]))
R, boot, disc, left = iqn.nstep_target(r, k, end, c, np.array([50, 50]), 0.9, 100, "minirace")
want = [sum(0.9 ** j for j in range(n)) for n in (7, 2)]
assert np.allclose(R, want) and np.allclose(disc, [0.9 ** 7, 0.9 ** 2]) and list(left) == [43, 48] and boot.all()
print("ok")
