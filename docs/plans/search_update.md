# Search update plan (2026-12-17, v3 after critique rounds 1 + 2)

**In Trackmania terms:** two of the cars stop driving "one input at a time". Every 0.5 s they save the car, try their
next 1.5 s up to 8 ways (the AI's own best guess, the best try from last time, and variations that hold a different
steering line), keep the best try, drive its first 0.5 s for real and plan again. Every try goes into the AI's
memory, so it learns what happens on lines it would almost never pick by itself, and the search cars get past hard
turns the AI can't take yet, so the AI also gets practice on what comes after. Champion tests and Play champion are
unchanged: the network still drives alone. This is the "search while training" Kris chose on 2026-12-17 (inspired by
Steve's Deep Dip 2 drive, YouTube EQyxfvucGP4). Search only feeds learning: no search-made runs, no hints, no PB inputs.

Base: `claude/project-thread-ycb5u3` at 059f2c3. IQN v1 only (`algo: "iqn"`); PPO and iqn2 untouched.
**Feature-freeze exception:** Kris asked for this update and picked search on the decision card (2026-12-17); record it
in CLAUDE.md like the depth picture's exception.

## Why search
- Saphire (update 3): the car flies off the turn after the ramp every lap. It needs "a different line held for
  ~1 s"; single random 50 ms inputs almost never add up to that, line bursts only sometimes, and a burst that would
  work is not followed up. A search car tries such lines at every 0.5 s and drives on with the one that survives.
- caelid_7: the sum of the AI's own best sectors (44.65) was 1.7 s faster than its champion (46.345); caelid_6: 44.72
  vs 47.64. Good lines exist but are rare. Search turns them into many samples next to the AI's own line.
- Steve: 3 x 1024 MLP, 144 inputs, no camera, 33 decisions/s, and mostly search (~2000 tries per window). Ours keeps
  the network in charge and uses ~8 tries, so it fits Kris's PC.

## Linesight check (main @ f6e7822, read 2026-12-17)
Nothing new since our 2026-12-13 learner update except per-worker random seeds (ours already differ). Still
different from Linesight and worth a cheap A/B later (settings only): PER off (`iqn_per` false; Linesight alpha 0),
no double-Q (needs a setting). Not part of this update.

## TICK 3.6 / 3.6.1
- TICK auto-updated to **3.6.1** on 2026-12-17 14:42 (`%LOCALAPPDATA%\TICK\current-version`). tickgym on PyPI is still
  **1.2.0** (2026-12-03, protocol 1). No Python client speaks TICK 3.6 yet, so tm_ai can't use 3.6 today; the 3.5.0
  services from `start_tick35.bat` (they run from `versions\3.5.0`) keep working.
- T1 (code): training / the dashboard start those services by themselves after a reboot.
- When tickgym 2.x appears: `pip install -U tickgym`, bump `requirements.txt`, run `python tm_ai.py check`. Not before:
  the new telemetry schema is unknown.

## Settings
- `iqn_search_cars` **2** (0..envs-1; 0 = off). Stored in iqn.json `search` for NEW IQN v1 runs (`layout_cfg`), so
  existing runs (TerraVia, caelid_*) keep 0 and resume byte-identically. For a run with `search` in iqn.json the
  setting is read at every start (Kris can change the count or set 0).
- `iqn_search_tries` **8** (2..16).
- Constants in search.py: `H_S` 1.5 s try length, `C_S` 0.5 s driven per branch, `MARGIN` 0.1 (reward units, ~3 m of
  progress at 0.03/m): a non-greedy try must beat the greedy try by more than this to be committed. Round 2 noted 0.1
  is about the value noise, so near-ties are coin flips (cheap); the 5-min line logs the winner-vs-greedy gap so S4
  can tune it. Survival dominates the score in hard spots (a failure costs ~8-10, a good try's q is ~+4).

## Message table (car <-> main) — fixed contract for agents A, B, C
All search messages go through `CarPool.send(i, msg)` (arms `sent[i]`, so a hung car is still caught) and get exactly
ONE reply, shaped like a step: `("step", obs, r, done, info, tm)`. `CarPool.send` passes a dict through unchanged
(no `np.asarray`, no coverage tuple). `car_worker`: a dict whose keys are exactly `{"spawn"}` is the old no-reply
control; `branch` / `restore` / `commit` dicts get one reply each. In `{"commit": a}`, `a` is `act_index(k)` (the
array the car steps with), like a normal action. Restore / branch replies are not counted as steps in
`CarPool.prof` (steps/s in the 5-min line).
| main sends | car does | reply |
|---|---|---|
| action (as today) | step; on lap end: reset unless in trial mode | step reply (as today) |
| `{"branch": True}` | trial mode ON, `env.branch_save()` | `("step", obs_now, 0.0, False, {"restored": True}, tm)` |
| `{"restore": True}` | `env.branch_restore()` (trial mode stays ON) | `("step", obs_at_branch, 0.0, False, {"restored": True}, tm)` |
| `{"commit": a}` | trial mode OFF, then step action a | step reply |
`{"spawn": ...}` stays a no-reply control (unchanged). A lap end while trial mode is ON does not reset the car but
still sets `info["terminal_observation"]` and `info["TimeLimit.truncated"]` exactly as today (cars.py:60-62), so
`end_code` stays right (lap limit / gym lost = 0, not a failure).
`hung()` / replacement during search: main gets the usual "car restarted" item -> `Search.reset(i)`.

## A. Car side: branch save / restore (env.py, cars.py, tests/tickgym.py)
- `TMEnv.branch_save()`: `g.discard` the previous branch snapshot, `g.snapshot()`, and store copies of an explicit
  allow-list `BRANCH_STATE` of per-lap attributes: everything reset() assigns per lap (env.py ~1180-1250) plus the
  attributes step() changes (`_s`, `_tick`, `phi`, `hist`, `s4`, `_rdq`, `_scan`/lidar cache, `_last_obs`,
  `np_random` state, ...). Copy = `copy.deepcopy` for each (they are small). NOT `fails`/`tloss`/`cov_spd`/`tm`
  (statistics, kept as they are). `branch_restore()` restores the snapshot and deep-copies the state back (many
  restores per save), returns the stored last obs. `close()` and `reset()` discard the branch snapshot.
- In trial mode the env also skips its statistics side effects: `_blame` (fails), `_track_loss` (tloss),
  `_offer_segment` (sec_best), `_finished` / `_offer_best` (best_run). Simplest: `self.trial` flag set by car_worker;
  any lap with a branch (`self.branched`, reset per lap) skips `_finished` / `_offer_best` / `_offer_segment` too.
- Test `tests/test_branch.py`: (1a) static guard: an ast scan of env.py step / reset / _read_lidar / _obs (and every
  method they call on self) and rewards.step_terms: every `self.X` / `env.X` attribute that is assigned, aug-assigned,
  subscript-assigned or mutated through a method call (`.append`, `.update`, ...) must be in `BRANCH_STATE` or
  `BRANCH_IGNORE`. (1b) dynamic guard: over a whole fake lap with checkpoints, `TICKGYM_FAKE_WALL` and a mid-start,
  every attribute whose value changed is listed. (2) identity: drive 40 steps, save, drive
  30 scripted steps A (crossing a checkpoint), restore, drive A again -> identical obs / rewards / done / info (minus timing); restore, drive
  30 other steps B, restore, A again -> identical; also with a lap end inside A (`TICKGYM_FAKE_WALL`). (3) through
  `car_worker` with a Pipe: the message table above.
- Fake tickgym: snapshot/restore must save and restore the FULL fake state (z, v, tick, flag, crashed, branch, rec,
  acc, brk, ...), otherwise the identity test proves nothing.
- Search laps never write `best_run` / `best_trace` (`_offer_best` / `_finished` skipped when the lap had a branch):
  TICK's `export()` after a restore is unverified. Section bests (`sec_best_<k>`) also skipped on such laps.
- Mid-start snapshot limit stays `max_snapshots_per_session - 2` (changing it would change existing runs' start
  points): the branch discards its old snapshot before taking a new one, so 62 + 1 fits. The fake's `discard` must
  really drop the snapshot and the fake must enforce the 64 limit (raise like tickgym's SnapshotLimitError).

## B. Search logic (new `search.py`, numpy only, no env, no torch) — independent of A
`Search(cars, tries, h, c, levels, modes, time_cost, rng)`; per search car a state machine.
- `s.next(i, obs, q_row, r, done, info, qfn) -> msg` for car i after each of its replies, where `q_row` = mean Q of the
  reply's obs (computed by iqn.py in the normal batched forward; `None` for a "car restarted" item) and `qfn(obs_batch)
  -> q [n, A]` (numpy in, numpy out) is called ONCE per branch at decision time on all tries' last obs, so every try's
  end is valued by the same weights (the net is republished every 20 updates, mid-branch). `msg` is either an int
  action or one of the dicts in the message table. `s.reset(i)` = start over (lap start, replaced car).
- `s.rows_kind(i)` -> "real" | "try": tells iqn.py how to collect the reply it just got (before `next`).
- Machine: lap start -> DRIVE greedy until step C -> BRANCH (`{"branch"}`) -> try 0..K-1, each up to H steps or the
  lap end, `{"restore"}` after each -> COMMIT: the winner's first C actions (first one as `{"commit": a}`, the rest
  as ints; open-loop, deterministic physics reproduces the try) -> BRANCH again. Lap end during DRIVE/COMMIT
  (trial mode off) -> the car resets itself -> `reset(i)`.
- Tries: 0 = greedy (argmax of q_row each step). 1 = the previous winner's actions C..H-1 then greedy (only if the
  previous winner was not greedy; else another offset try). 2..K-1 = greedy with one steering offset: constant
  +-(1..levels/5) levels from the argmax, held for a random 4..H steps from a random step in [0, C); 25 % of them also
  hold a random throttle mode (gas-weighted like `GAS_P`). Throttle otherwise argmax.
- Score on ONE horizon (H steps + a full mini-race), so giving up never wins:
  - try reached H steps, or the lap ended with end code 0 (lap limit, gym lost): sum(r) + max(qfn(last obs)) (q at the
    act time-left fraction, as driving uses);
  - lap ended "finished": sum(r);
  - lap ended any other way (end code 2) after j steps: sum(r) - time_cost x ((H - j) + H_mr) where H_mr = mini-race
    steps from `mr_len(cfg, steps)` (passed in; the learner charges a failed race the time cost for the rest of its
    mini-race; iqn.py:132). Search gets `end_code` results from iqn.py (`info` + a helper), not its own rules.
  - winner = best score, but a non-greedy try must beat try 0 by > MARGIN; ties -> lower index.
- Stats for the 5-min line: branches, winner kind (greedy / kept / offset) counts, mean (winner - greedy) score.
- Tests `tests/test_search.py`: fake 1-D car answering the message table; order of messages; commit = winner's
  first C actions; elite carry-over; failure scoring (a try that crashes early never beats a slow surviving try);
  margin; reset on "car restarted".

## C. Wiring in iqn.py (+ config.py, dashboard.html, CLAUDE.md) — after A and B land, against the contract above
- `layout_cfg`: new IQN v1 runs get iqn.json `search: true`; `cfg["_iqn_search"]` = min(iqn_search_cars, n_env - 1)
  if `search` else 0. 0 -> no Search object, loop byte-identical to today.
- Start log: "IQN search: N cars try K ways every 0.5 s (search laps drive ~25x fewer real laps; that's expected)".
- Search cars: `greedy_lap`/`risk_lap` False, skipped by `next_greedy`/`next_risk` round-robin, no spawn control.
  During the PPO warm start (`ppo is not None`) search cars drive normally (no q rows).
- Search cars' real laps skip `tracker.add`, `stuckw`, `ramp`, `guard` (they survive more than the net alone and would
  skew section rates, the difficulty input and the collapse guard); they still log lap events with `search: 1`.
- `policy()` overwrites `cur_ng` / `lap_rnd` for every row: set search rows' flags after it. Restored replies don't
  count in `ctr[0]`. "car restarted" clears `tpend[i]` too and calls `Search.reset(i)`.
- Dedupe drops nearly all commit rows (the winner's try rows came first): fine, don't over-engineer the commit path.
- Main loop for a search car's item: if `info.restored` -> no `collect`, no `ctr[0]`, just `cur_obs`. Else
  `collect(..., trial=(kind == "try"))`: trial rows go to a per-car `tpend[i]`; at a try's end (H steps or lap end)
  flush `tpend[i]` like the done branch with `end = end_code(info)` if the lap ended, else 0 bootstrapping from the
  try's last obs; no lap accounting for try ends (skip everything from iqn.py:1603 on). At a branch, first flush
  `pend[i]` as truncated windows bootstrapping from the branch obs (end 0).
- q for search cars comes from the same batched forward as the other cars (`choose(..., qout=)` returns the q rows),
  but search rows don't go through epsilon / Boltzmann / bursts / `cur_ng`: their action comes from `Search.next`.
- n-step cut flags: greedy and committed actions `ng` False; offset / kept actions `ng` True (as bursts).
- Dedupe: per search car a set of `hash((obs.tobytes(), a))` over the last 2 branches; a row whose first (obs, a)
  was already added is skipped (try 0 re-drives the previous commit; commit re-drives the winner).
- Lap events of search cars' real laps: `search: 1`. 5-min line: "search: B branches, winners greedy X % / kept Y %
  / offset Z %, +G over greedy; search laps N, F % finished, best T s".
- Settings in config DEFAULTS + dashboard F + SECTIONS (IQN, More, `iqn: 1`); CLAUDE.md bullet incl. the freeze
  exception.
- Test `tests/test_search_train.py`: 1-min fake IQN run (TMAI_IQN_WARMUP=3000, 3 cars, iqn_search_cars 1,
  TMAI_PROF_S=20): no crash, search lap events, the search line prints, replay grows, non-search laps normal, an old
  run (iqn.json without `search`) gets no search. Then `TICKGYM_FAKE_CORNER=1` with `iqn_gas_brake: true`: report
  how often the search car vs a normal car takes the corner with gas+brake in the last third (numbers, no assert).

## D. Start the TICK 3.5 services when needed (common.py, iqn/train_ppo start, dashboard.py) — independent
- `common.tick_services_up()`: TCP connect 127.0.0.1:46321 and :46323 (0.5 s).
- At training start (PPO + IQN, before the cars) and dashboard start, Windows only: not up, `start_tick35.bat` next to
  tm_ai.py, and `%LOCALAPPDATA%\TICK\current-version` not 3.5.x -> run it (new console), wait up to 20 s, log
  "Started the TICK 3.5 services (TICK X updated itself; tickgym 1.2 needs 3.5)". An open port does not prove which
  TICK answers: if the cars then fail with a version error, `tick_version_hint` (also naming start_tick35.bat) explains.
- Test: unit test with monkeypatched port check / os.name / a temp bat.

## Not doing (and why)
- Search-made final runs, hints: Kris chose search while training only.
- Distillation / margin loss toward the winner (AlphaZero policy target): later, only if needed (S4).
- Steve-size network (3 x 1024): the GTX 1650 learner already runs ~42 updates/s at 512 wide.
- TICK 3.6 client: no tickgym exists for it.

## S4 (later, only if needed)
A/B with seeds: `python tm_ai.py ab --maps <map>|<pb> --minutes 120 --seeds 2 --set iqn_search_cars=0` (and against
`iqn_burst 0.5`). If search doesn't win on the no-random median: add a large-margin loss (DQfD) on committed steps.

## How Kris runs it
Don't touch the running TerraVia run. After it is stopped and this is merged: start a NEW IQN run (search is on for
new runs, 2 cars). Judge by `python tm_ai.py timeline <run>` no-random medians vs the previous best run on that map.
