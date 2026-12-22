"""SectionTracker: with the AI's route on the same road as the PB (< 15 m), neither 5 laps on the PB route nor the
periodic retry moves the target line back to the PB; with another road both still do.
Usage: python tests/test_section_same_road.py   (seconds)"""
import os, shutil, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "tests"), str(REPO)]
import numpy as np  # noqa: E402
import tm_ai as T  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="tmai_same_road_"))
FAILS = 0


def trace(dx):                                              # 1000 m along z, checkpoint 1 halfway; dx = m to the side
    z = np.linspace(0, 1000, 201)
    return np.stack([np.full(201, dx), 0 * z, z, np.arange(201) * 5.0, np.where(z >= 500, 1.0, 0.0)], 1)


for dx, wr, want in ((6.0, 5, "ai"), (6.0, 0, "ai"), (40.0, 5, "pb"), (40.0, 0, "try")):
    np.save(TMP / "pb_trace.npy", trace(0.0))
    np.save(TMP / "sec_best_0.npy", trace(dx)[:101])
    T.write_json(TMP / "sections.json", {"n": 2, "mode": ["ai", "pb"], "since": [1.0, 1.0]})   # switched long ago
    tr = T.SectionTracker(TMP, {"pb_file": "x"}, 2)
    tr.wr[0] = wr
    tr.update()
    ok = tr.mode[0] == want
    FAILS += not ok
    print(("PASS" if ok else "FAIL"), f"AI route {dx:.0f} m off, {wr} laps on the PB route -> {want}", "" if ok else tr.mode)
shutil.rmtree(TMP, ignore_errors=True)
print("ALL PASSED" if not FAILS else f"{FAILS} FAILED")
os._exit(1 if FAILS else 0)
