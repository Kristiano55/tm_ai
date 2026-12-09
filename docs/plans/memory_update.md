# Plan: memory update (2026-12-09)

Goal: a better driver on caelid (champion 45.066 s, PB 44.10 s), and the AI should remember the last couple of
seconds. Kris asked for this update himself, so it is an exception to the feature freeze. Build the smallest
version that does the job, then prove it with an A/B run before trusting it.

## Where things stand
- caelid_8 (IQN v1, wide net, grid8 picks): 45.066 s champion, best training lap 44.920 s. Gaps to the PB are in
  S7, S8 and S10. In S7 and S8 even its own best section drives are 0.15 to 0.2 s slower, so it has not found the
  PB's line there.
- The network's inputs cover 0.25 s of history: 5 past steps of car state and 3 older actions. It cannot tell how it
  entered a drift, a jump or a slide one or two seconds earlier.
- Its action values are near-ties (gaps of 0.0001 to 0.0015 on half the champion's steps). Every start point is
  an exact snapshot, so the driving is fragile: small input changes flip its choices.
- `main` has 6 commits that `iqn2` lacks:
  - Start shake (`mid_jitter_s` 0.5, PPO and IQN): practice starts are no longer exact snapshots. This targets
    the fragility directly.
  - Depth picture (PPO only, off by default).
  - TICK 3.5 / tickgym 1.2 checks.
  - Dashboard view work.
  Merging `main` into `iqn2` gives conflicts in CLAUDE.md, config.py, dashboard.html, env.py, iqn.py and
  rewards.py.

## Items

### 0. Merge `main` into `iqn2` (me, before the helpers start)
The helpers' code must sit on top of the start shake and the depth-picture input pattern. I resolve the
conflicts myself and run the full test set. After this, `iqn2` holds everything and can later go to `main`.

### 1. Memory inputs (`memory`, default on for NEW runs; helpers A + B)
"What the car did over the last 2 s" is appended at the END of the non-lidar block, after the depth picture. This
follows the depth picture's pattern (`self.N_BASE` grows, and `migrate` widens PPO checkpoints with zero weights).

The block holds 8 samples, 0.25 s apart (0.25 s to 2.0 s ago). Each sample has 7 values:
- forward speed / 100
- sideways speed / 50
- yaw rate / 3
- steer sent / 127
- gas (0/1)
- brake (0/1)
- wheels on the ground / 4

That is 56 floats. The lag in steps is round(k x 0.25 s / step length), so it is right at 30 ms and 50 ms steps.

- **Reset at lap start:** every sample is filled with the spawn state.
- **Mid-track start:** the samples are filled with the restored state; the start-shake steps then fill them
  naturally.
- **Tests and Play:** they use the same code path, so there is nothing extra to do.
- **Helper A (env.py + fake tickgym only):**
  - `TMEnv` reads `cfg.get("_mem", False)`, keeps a deque of per-step tuples and appends the block.
  - `N_MEM_LONG = 56` is a module constant.
  - Unit test: the block is zero-free after a few steps, resets at lap start, and fills on a mid-start.
- **Helper B (iqn.py, train_ppo.py, packs.py):**
  - IQN: `layout_cfg` stores `"mem"` in iqn.json. New runs use the setting; existing runs without the key are off
    (IQN checkpoints don't convert). `n_in` follows the env.
  - IQN v2: always off (its float block and camera layout stay as they are).
  - PPO: levels.json `"mem"`. Turning it on widens the checkpoint with zero weights (first actions identical);
    turning it off drops the columns (`migrate` handles both directions, like depth_view). A `fit_mem(cfg, model)`
    helper works like `fit_depth` for drive and transfer.
  - Packs: store `mem` in model.json. Bump `CODE_VERSION`, and add the new fingerprint to hub_template compat.json.
  - Interface between A and B: only `cfg["_mem"]` (bool) and `env.N_MEM_LONG`.

Skipped on purpose: an LSTM. It needs sequence replay for IQN (R2D2-style), sequence rollouts for PPO, plus
hidden-state handling in SIL, the tester, Play, packs, car replacement and mid-starts. That is about 10x the code for
an unproven gain. The 2 s input block gives most of the "how did I enter this" information at a fixed size. Upgrade
to an LSTM only if the A/B shows the memory block helps and a longer memory is the limit.

### 2. A/B of one setting (`ab --set`; helper C, cli.py only)
`python tm_ai.py ab --maps <map>|<pb> --minutes 60 --set memory=false` trains two fresh runs of the SAME algo,
one with the current config and one with the override. It reuses `run_trial` and the existing ab table: best time,
furthest progress, and finish rate at 1/4, 1/2 and 1 of the time. Kris runs it on caelid. Memory stays on only if it
wins, or at least ties.

### 3. Fake "memory needed" track (helper D, tests/tickgym.py + one test)
`TICKGYM_FAKE_MEMORY=1` works as follows:
- On half of the laps (random per reset), the car gets a sideways kick of 3 m/s for 0.2 s at z 250 to 260. That is
  visible in the 0.25 s history only briefly, but it stays in the 2 s memory block.
- At z 350, laps that had the kick must be under 30 m/s, or they hit a wall (speed 0 for the rest of the lap).
  Laps without the kick can go flat out. At 60 to 80 m/s the 100 m between them takes 1.25 to 1.7 s, so only
  the memory block still holds the kick.
- Test: 3-minute fake IQN runs with memory on and off, through `ab --set` once C lands (else two `run_trial`
  calls). Report the finish rate of the last third. Memory on must be clearly higher. If it isn't, report that
  honestly and keep the default on only if Kris agrees.

## Not in this update
New rewards, new algorithms, LSTM / transformer, a bigger network, IQN v2 changes, and dashboard features. The only
dashboard change is the Settings row for `memory`, which I add.

## Testing (all helpers + me after merging)
- py_compile and the dashboard script check.
- All tests/test_*.py that exist.
- A fake PPO run, then resume with memory on: identical first actions after the conversion.
- A fake IQN new run (memory on) and a resume of an old-layout IQN run (memory off, identical).
- Play champion on both.
- A real-game probe on a caelid_8 copy: the old run resumes, and the memory flag stays off.
- Commit on `iqn2`, push the `iqn2` branch, update CLAUDE.md and the vault.

## Risks
- The merge of `main` touches the same files as the helpers. That is why it is done first and alone.
- A 56-input block raises the obs cost slightly (deque reads only, no extra TICK calls).
- IQN v1 new runs get a different `n_in`. Existing IQN runs are untouched.
