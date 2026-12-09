# Plan: memory update (2026-12-09, revised after an outside review)

Goal: a better driver on caelid (champion 45.066 s, PB 44.10 s), with a memory of the last 2 s. Kris asked for this
update himself, so it is an exception to the feature freeze. Build the smallest version, keep it OFF by default, and
let an A/B on the real map decide whether it stays on. That matches Kris's own earlier memory note: "Off by default
until it proves itself".

## Changes after the review
- **Merge `main` first** (start shake + depth picture) and fix it:
  - `depth_on` ignores iqn2.
  - The start shake is off for iqn2 (its frontier start prefix would miss the shake steps).
  - caelid_8 gets the shake on its mid-track starts after the resume. This is intended: it targets the fragile
    near-tie driving.
- **Name:** `recall`, not mem. `TMEnv.N_MEM` and `self.mem` (the 5-step history) already exist.
- **Smaller block:** 4 samples at 0.5 / 1.0 / 1.5 / 2.0 s ago. Each sample is:
  - sideways speed / 30
  - yaw rate / 5
  - steer sent / 127
  - speed / 100
  That is `N_RECALL` = 16 floats. Gas, brake and wheel contact are left out: the last-action and wheel inputs
  already carry them.
- **New runs only, both algorithms, fixed per run:**
  - Setting `recall` (default false) is read only when a run has no model yet.
  - It is stored in levels.json (PPO) or iqn.json (IQN). A missing key means off, so existing runs never convert
    and caelid_8 and every PPO run resume byte-identically.
- **Placement:** after the surface block and BEFORE the depth picture. The depth picture stays the last optional
  block, so `widen_columns` toggling depth still works. `fit_depth` must count recall.
- **Mid-track starts:**
  - `_shake` calls `g.step` directly, so it must push recall samples itself.
  - The start points built from a replayed record store the last 2 s of samples (`st["recall"]`), and the
    restore loads them.
  - Lap start fills the samples with the spawn state.
- **Packs:** refuse to export recall runs (like depth). No fingerprint bump.
- **IQN v2:** recall is always off.
- **A/B:** at least 2 seeds per arm.

## Helpers (4, low effort, separate files)
Shared interface (fixed before they start):
- `cfg["_recall"]` (bool) is set by the trainers. TMEnv reads `bool(cfg.get("_recall")) and algo != "iqn2"`.
- The constant is `env.N_RECALL = 16`. The instance `self.N_BASE` grows by 16 when recall is on, before depth.

**A. env.py (+ tests/test_recall.py):**
- A deque of per-step samples, fed in `reset`, `step`, `_shake`, and when start points are built and restored.
- `fit_depth` -> `fit_layout(cfg, model)`. It sets both `depth_view` and `_recall` from the model's input count;
  keep the `fit_depth` name as an alias for callers.
- Test: the block fills, resets at lap start, carries over on a mid-track start, and an env with recall off gives
  the old obs exactly.

**B. Wiring:**
- train_ppo.py:
  - On a new run, set `_recall` from the setting; on a resume, from levels.json `recall`.
  - Write it to levels.json and pass it in cfg to cars and the tester.
  - `migrate()` new_base counts recall.
- iqn.py: `layout_cfg` adds `recall` to iqn.json (new runs: the setting; else False) and sets `cfg["_recall"]`.
- packs.py: refuse recall runs.
- cli.py: drive / transfer / check use `fit_layout`.
- Base runs: levels.json in the base folder is handled the same way.

**C. `ab --set key=value [--seeds 2]`** (cli.py `ab` only, separate function):
- Same algo; arms are named `ab_base_<i>_s<k>` and `ab_set_<i>_s<k>`.
- Uses `run_trial` and the existing table, with the mean of the seeds per arm.
- B and C both touch cli.py, so C only edits the `ab` function and its argument parsing.

**D. Fake memory gate** (tests/tickgym.py + tests/test_recall_gate.py), `TICKGYM_FAKE_RECALL=1`:
- The kick flag comes from a seeded hash of the reset seed, or from the gym's rng that `reset(seed)` reseeds. It
  is saved in snapshots.
- On flagged laps the car gets a sideways velocity kick at z 250 to 260 for 0.2 s, visible in sideways speed and
  yaw only. Its position is put back after the kick, so the line offset does not reveal it.
- Full gas and |steer| < 20 are forced between z 200 and 330 (crash otherwise). No early braking can latch the
  flag.
- At z 350, flagged laps must be under 30 m/s (else a wall, speed 0). Unflagged laps can go flat out.
- Test: the gate is deterministic (same seed, same outcome) and snapshots keep the flag. A short IQN smoke run
  with recall on runs.

## Me
- The merge and its fixes.
- Settings rows for `recall` (Learning section, plus IQN), config DEFAULTS.
- Review and merge the 4 branches.
- Tests: all test files, a fake PPO resume of an old run (identical), a fake IQN new run with recall, and a resume of
  an old IQN run.
- Update CLAUDE.md and the vault, commit, and push `iqn2`.

## Not in this update
LSTM (about 10x the code: sequence replay for IQN, sequence rollouts for PPO, hidden state in SIL / tester / Play /
packs / car replacement), new rewards, new algorithms, and turning recall on for existing runs.
