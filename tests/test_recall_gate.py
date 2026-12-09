"""Fake memory gate (TICKGYM_FAKE_RECALL=1). Run: PYTHONPATH=tests python tests/test_recall_gate.py"""
import os, sys, importlib, contextlib
os.environ["TICKGYM_FAKE_RECALL"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tickgym as tg

L = 1000.0
def fresh(on=True):
    if on: os.environ["TICKGYM_FAKE_RECALL"] = "1"
    else: os.environ.pop("TICKGYM_FAKE_RECALL", None)
    return importlib.reload(tg)

def gym(seed):
    g = tg.Client().open_map("x").connect(None, None)
    return g, g.reset(seed=seed)

def lap(policy, seed, ticks=5):
    """policy(z) -> (accelerate, brake, steer). Returns (finished, crashed, kicks seen, final z)."""
    g, _ = gym(seed); kicks = 0
    for _ in range(4000):
        acc, brk, st = policy(g.z)
        t = g.step(ticks, steer=st, accelerate=acc, brake=brk)
        if t.vehicle.linear_velocity[0] != 0: kicks += 1
        if g.z >= L: return True, g.crashed, kicks, g.z
    return False, g.crashed, kicks, g.z

FULL = lambda z: (True, False, 0)
def BRAKE_AT_ZONE_END(z):          # forced zone passed, brake to 30 m/s before the wall, then gas again
    if z < tg.RZ_END: return True, False, 0
    if z < tg.RWALL: return False, True, 0
    return True, False, 0
def BRAKE_IN_ZONE(z):
    return (False, True, 0) if z >= 300 else (True, False, 0)

def seeds_by_flag():
    f = next(s for s in range(100) if tg._recall_flag(s))
    u = next(s for s in range(100) if not tg._recall_flag(s))
    return f, u

def test_flag_deterministic_and_mixed():
    fresh(True)
    flags = [tg._recall_flag(s) for s in range(200)]
    assert 60 < sum(flags) < 140, sum(flags)                 # roughly 50/50
    assert [tg._recall_flag(s) for s in range(200)] == flags  # same seed, same flag
    g1, _ = gym(7); g2, _ = gym(7)
    assert g1.flag == g2.flag == tg._recall_flag(7)
    assert {gym(None)[0].flag for _ in range(40)} == {True, False}   # seed None: random

def test_same_seed_same_lap():
    fresh(True)
    f, u = seeds_by_flag()
    for seed in (f, u):
        a = lap(BRAKE_AT_ZONE_END, seed); b = lap(BRAKE_AT_ZONE_END, seed)
        assert a == b, (a, b)

def test_snapshot_keeps_flag():
    fresh(True)
    f, u = seeds_by_flag()
    g, _ = gym(f)
    for _ in range(10): g.step(5, steer=0, accelerate=True, brake=False)
    snap = g.snapshot()
    g2, _ = gym(u)                                            # another lap, other flag
    assert g2.flag is False
    g2.restore(snap)
    assert g2.flag is True and g2.z == g.z

def test_flagged_full_gas_hits_wall():
    fresh(True)
    f, _ = seeds_by_flag()
    done, crashed, kicks, z = lap(FULL, f)
    assert not done and crashed and tg.RWALL - 1 - 1 <= z <= tg.RWALL, (done, crashed, z)

def test_flagged_brake_after_zone_passes():
    fresh(True)
    f, _ = seeds_by_flag()
    done, crashed, kicks, z = lap(BRAKE_AT_ZONE_END, f)
    assert done and not crashed

def test_unflagged_full_gas_passes():
    fresh(True)
    _, u = seeds_by_flag()
    done, crashed, kicks, z = lap(FULL, u)
    assert done and not crashed

def test_brake_in_zone_crashes_and_steer_too():
    fresh(True)
    f, u = seeds_by_flag()
    for seed in (f, u):
        done, crashed, _, z = lap(BRAKE_IN_ZONE, seed)
        assert crashed and not done and z < tg.RZ_END
    g, _ = gym(u)
    for _ in range(100):
        g.step(5, steer=0, accelerate=True, brake=False)
        if g.z > 210: break
    g.step(5, steer=60, accelerate=True, brake=False)          # steering 60 in the zone
    for _ in range(5): g.step(5, steer=0, accelerate=True, brake=False)
    assert g.crashed

def test_kick_only_on_flagged_laps_in_window():
    fresh(True)
    f, u = seeds_by_flag()
    for seed, want in ((f, True), (u, False)):
        g, _ = gym(seed); seen = []
        for _ in range(400):
            t = g.step(5, steer=0, accelerate=True, brake=False)
            if g.z >= tg.RZ_END: break
            if tg.RKICK0 <= g.z < tg.RKICK1 or t.vehicle.linear_velocity[0] != 0:
                seen.append((g.z, t.vehicle.linear_velocity[0], t.vehicle.angular_velocity[1]))
        kicked = [x for x in seen if x[1] == 3.0]
        assert bool(kicked) == want, (seed, seen)
        assert all(tg.RKICK0 <= z < tg.RKICK1 and yaw == 0.5 for z, _, yaw in kicked)
        assert all(0 <= z < tg.RKICK1 for z, _, _ in seen) and all(x[1] in (0, 3.0) for x in seen)

def test_switch_off_is_old_behaviour():
    fresh(False)
    try:
        assert tg.RECALL is False
        g, t = gym(0)
        assert g.flag is False
        done, crashed, kicks, z = lap(FULL, 0)
        assert done and not crashed and kicks == 0
        g2, _ = gym(3); g2.step(5, accelerate=True, brake=False, steer=0)
        assert g2.snapshot().id >= 1
    finally:
        fresh(True)

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
    print("all recall gate tests passed")
