"""Loss map (lossmap.py): synthetic traces -> zones with the right causes; then the real caelid_9 / caelid_10 traces
(copied to a temp dir) -> report printed. Usage: python tests/test_lossmap.py -> PASS/FAIL, exit 1 on failure."""
import shutil, sys, tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import lossmap  # noqa: E402

FAILS = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        FAILS.append(name)


def trace(speed, offset, length=4000.0, cp_every=400.0):
    """Straight track along x; speed(s) m/s and lateral offset(s) m as functions of distance s; 50 ms samples."""
    rows, s, t = [], 0.0, 0
    while s <= length:
        rows.append([s, 100.0, 500.0 + offset(s), t, min(int(s // cp_every), int(length // cp_every))])
        s += speed(s) * 0.05
        t += 5
    rows.append([length, 100.0, 500.0, t, int(length // cp_every)])
    return np.array(rows)


def ai_speed(s):
    if 800 <= s < 1700:
        return 50.0            # long slow stretch: any 400 m zone in it is already slow at entry
    if 2000 <= s < 2300:
        return 58.0            # wide line keeps more speed ...
    if 2300 <= s < 2700:
        return 45.0            # ... then slow
    if 3200 <= s < 3500:
        return 54.0            # on a wide line in 3200-3500, slower there
    return 60.0


def ramp(s, a, b, h, r=100.0):
    return h * float(np.clip(min(s - a, b - s) / r, 0.0, 1.0))


def ai_offset(s):
    return ramp(s, 1950, 2350, 12.0) + ramp(s, 3100, 3600, 15.0)


tmp = Path(tempfile.mkdtemp(prefix="tmai_lossmap_"))
syn = tmp / "syn"
syn.mkdir()
check("missing files -> None", lossmap.loss_map(syn) is None and lossmap.write_report(syn) is None)
pb = trace(lambda s: 60.0 if not (2000 <= s < 2300) else 55.0, lambda s: 0.0)
np.save(syn / "pb_trace.npy", pb)
np.save(syn / "champ_trace.npy", trace(ai_speed, ai_offset))
m = lossmap.loss_map(syn)
check("loss map computed", m is not None and len(m["sectors"]) == 10)
zs = m["zones"] if m else []
for z in zs:
    print(f"  zone {z['start_m']:.0f}-{z['end_m']:.0f} m {z['lost_s']:.2f} s {z['cause']}")


def zone_at(a, b):
    return [z for z in zs if z["start_m"] < b and z["end_m"] > a]


check("slow stretch 800-1200 -> entry speed", any(z["cause"] == "entry speed" for z in zone_at(900, 1600)))
check("wide line then slow 2300-2700 -> line, then speed",
      any(z["cause"] == "line, then speed" for z in zone_at(2350, 2650)))
check("off line 3200-3500 -> line", any(z["cause"] == "line" for z in zone_at(3250, 3450)))
check("total delta > 0", m is not None and m["total_delta_ms"] > 0)
text = lossmap.write_report(syn)
check("report files written", text and (syn / "lossmap.txt").exists() and (syn / "lossmap.json").exists())
print(text)

for run in ("caelid_9", "caelid_10"):
    src = Path("/mnt/user-data/uploads/tm-ai/runs") / run
    if not (src / "pb_trace.npy").exists():
        print(f"SKIP {run} (no real traces here)")
        continue
    dst = tmp / run
    dst.mkdir()
    for f in src.glob("*_trace.npy"):
        shutil.copy(f, dst)
    text = lossmap.write_report(dst)
    check(f"{run} report", bool(text))
    print(text)
    if run == "caelid_10":
        z = lossmap.loss_map(dst)["zones"]
        check("caelid_10: S3 entry speed + S7 line, then speed",
              any(x["sector"] == 3 and x["cause"] == "entry speed" for x in z)
              and any(x["cause"] == "line, then speed" and 3000 <= x["start_m"] <= 3200 for x in z))

shutil.rmtree(tmp, ignore_errors=True)
print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
