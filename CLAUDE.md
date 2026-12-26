# tm_ai — Trackmania 2020 RL agent on tickgym

Owner: Kris (Kristiano55). Windows PC, Ryzen 5 5600, Python 3.12, TICK 3.6.1 + tickgym 1.3.0 (1.3 = TICK 3.6; 1.2 = TICK 3.5) at `%LOCALAPPDATA%\TICK`.
Install folder on his PC: `C:\Users\Kris\Documents\tm-ai`. Maps: `C:\Users\Kris\Documents\Trackmania\Maps\...`.
He is a TM2020 TAS / SpeedTAS player, not an ML engineer: explain changes in Trackmania terms, keep replies short.

## Standing rules for every task
- Existing runs must convert and resume; new inputs/actions start neutral (same first actions after conversion).
- PPO is primary; IQN must keep running (skip unsupported features there with a clear message).
- Pure AI learning: never imitate PB/WR/pack inputs, never bruteforce.
- Test only what the change touches on the fake tickgym, plus one short PPO resume smoke test; no screenshots
  unless the UI changed; read only the code you need.
- Finish with: update CLAUDE.md if behaviour changed, commit, push to main.
- Report in at most 10 lines: what changed, settings added (name + default), tests run, anything not done.
- Feature freeze: no new features (hub, packs, base, dashboard, new inputs, new rewards, new algorithms) until one
  real map beats its PB. Only fixes, simplification and tuning. (Kris-approved exceptions: dashboard views, the
  depth picture, IQN search while training (2026-12-17), grip inputs from tickgym 1.3 (2026-12-18).)

## What it is
An AI that learns to drive Trackmania 2020 maps through **tickgym** (https://tm.achepta.com/tickgym/), a Python
library that runs the game's own deterministic physics via TICK. The same seed + inputs always give the same race.
Gyms can `snapshot()` / `restore()`, cast lidar rays, read telemetry, and `export()` a run as TICK input text.
Nothing is shown in the game window: laps are simulated; results are saved as TICK input files (`*.txt`).

## Files
- `tm_ai.py` — thin entry point: `python tm_ai.py selftest|train|drive|bench|transfer|diagnose` (settings from
  `config.json`), packs/hub `tm_ai.py export|import|publish|verify|benchmark <target>` and `tm_ai.py hub
  list|search|import|refresh|verify-pending`. Re-exports every module below, so `import tm_ai as T` (iqn, packs, hub,
  tests) and the dashboard's commands work unchanged. Dispatches to `iqn.py` when `algo == "iqn"`.
  Import order (no cycles): common <- rewards <- env <- cars <- train_ppo <- cli <- tm_ai (each `from x import *`).
- `common.py` — shared helpers + constants: telemetry groups, EXTRA_NAMES, steering levels / `action_space` /
  `steer_value`, GAS/BRAKE/MODE_VEC, watchdog + `freeze_guard`, surface vocabulary, `say` / JSON / npy / `atomic_save`,
  line geometry (`make_line`, `line_progress`, `trace_to_profile`), `trace_record`, `map_targets`, `build_guide`,
  FAIL_ENDS, `raise_priority`, `time_budget`.
- `rewards.py` — every reward term: `step_terms` (all per-step terms of TMEnv.step, same order + state updates),
  `give_up_cost`, `finish_bonus`, `hit_penalty`, `pointless_release`; reward state: `freeze_preset`, `champion_ghost`,
  `HitRamp`, `Coverage`.
  `champion_test` (2026-12-24): ONE champion test for PPO and IQN (best of N, promotion, line + ghost, target check, rollback);
  the two test processes only bring their own `drive(seed)` and `save()`.
- `env.py` — `TMEnv` (observations, progress, lap rules: stuck / off-zone / far off line / behind ghost / timeout,
  mid-track starts), `SectionTracker`, `n_sections`, `StuckWatch`.
- `cars.py` — `car_worker`, `CarPool` (asynchronous cars: each car process steps as soon as its own action arrives,
  pipes + `connection.wait`), `make_pool_vecenv`, profiling (`prof_summary`, `prof_line`), `bench`.
- `train_ppo.py` — PPO (SB3): `make_model`, `migrate`/`transfer_policy`, **champion tests in a separate spawn process**
  (`ppo_test_worker`, fed EMA weights by the callback; rollback via `ROLLBACK` file), `_make_callback`,
  `prepare_guide`, base runs, `train`, `run_episode`, `replay_champion`, `drive`, `transfer`.
- `cli.py` — `selftest`, `check`, `diagnose` (+ shared `run_trial`), `pack_cli`, `main()`.
- `lossmap.py` — loss map (view only, numpy): where the AI loses time to the PB (sectors, per-50 m delta/speed/line
  offset, top 5 zones + cause) -> `lossmap.txt` + `lossmap.json`; `python tm_ai.py lossmap [run]`, also at IQN train end.
- `timeline.py` — run timeline (view only, stdlib + numpy): `python tm_ai.py timeline <run> [<run> ...] [--every 20]
  [--runs-dir DIR]` -> per resume segment and N-min bucket: steps, no-random laps from the spawn (finished/total,
  median, p10, best), test best/median, v, value loss, marks C (promoted) K (kick) B (blow-up in train.log); settings
  that differ between the runs; median at 1h/2h/3h. Also written to runs/_timeline.txt. Judge runs by these medians.
  An all-maps run (`runs/_base/<name>`) gets one block per map.
- `new_map.py` / `new_map.bat` — add maps to the one AI for every map (Kris asked 2026-12-23; freeze exception): paste TMX map IDs or
  links -> each map from trackmania.exchange into `maps_folder`, the record's ghost -> TICK input file (own GBX / LZO / input-bit reader,
  stdlib), replayed in TICK and only used when the time matches to the ms -> config.json map_pool + max_lap_seconds (>= 1.5 x the slowest
  record); old config kept in `old/`. World record = trackmania.io, only after Kris typed a contact (that
  site's API rules demand one in the User-Agent; kept in `runs/_tmio_contact.txt`; never fill one in), else TMX's copy of the online
  leaderboard (`/api/maps/getonlinerecords`, up to a few days old), else the fastest of the 3 best TMX replays. Action keys (steering
  limits 20-100 %, button bits 15/17/19/21/23, a press switches, the same key again = off) are written as fractions ("steer 0.4" =
  tickgym FLOAT_STEER): until 2026-12-24 they were ignored and such records never replayed (3 of the 7 world records use them). A map that is in the pool already gets the world record when it is faster (same map file: its folder and
  champion stay). Refuses while training runs. Never copy GBX.NET.LZO (GPL). tests/test_new_map.py.
- `npq.py` — the driving network's action values in NumPy, worked out by the cars themselves (see "Each car works out its own
  steering values"); no torch.
- `boot.py` — light entry points of the spawned car / IQN learner processes (report import errors such as 1455).
  Cars must not import torch (common / rewards / env / cars; `N_PRIV` lives in config.py for that): it took ~0.25 GB of RAM per car
  until 2026-12-23 (Linux: 514 -> 39 MB per car). Checked by tests/test_universal.py.
- `iqn.py` — Linesight-style learner: IQN (dueling, 64-dim cos embedding, N=8/K=32, kappa 5e-3), replay buffer
  (float16), 3-step returns, 7 s **mini-races** (time-left input appended, random per sample, gamma 0.999 -> 1),
  epsilon + Boltzmann exploration (eps points from `iqn_eps_*` settings), Linesight LR schedule, soft target updates,
  **learner in its own process** (`learner_proc`; 2 torch threads, CUDA if `iqn_device` allows; owns net/tgt/opt,
  saves `latest.pt`, handles `ROLLBACK`), **replay in shared memory** (`SharedReplay`, written by the driving loop
  under a lock), weights published to the driving copy every 20 updates via a shared float array; cars driven
  asynchronously through `T.CarPool`; `iqn_reuse` is a target, cars never wait; **champion tests in a
  separate spawn process** (sends `ROLLBACK` file to the learner), optional **warm start** (`iqn_warm_run`: ~50k
  steps of a PPO run's `champion.zip`, eps 0.1, into the replay memory; fresh runs only; an IQN run there = see
  "New IQN run from another run").
  Saves `latest.pt`, `champion.pt`, `iqn.json`.
- `ppo_ext.py` — `PrivPolicy` (asymmetric critic: last `N_PRIV` inputs masked to 0 for the actor; `aux_head`),
  `TMPPO` (train() = normal PPO update, then 4 extra steps of self-imitation + aux losses), `SILBuffer`, `aux_labels`.
  Its own module so saved models reference `ppo_ext.*` (not `__main__`).
- `packcheck.py` — pack safety checks (stdlib + numpy; byte-identical copy in `hub_template/tools/`).
- `packs.py` — brain packs: `export_pack` (run or `base:NAME` -> data-only zip), `import_pack` (safe: never unpickles
  or runs pack content; rebuilds a local SB3 model, remaps surface one-hots to the local vocabulary), `CODE_VERSION`,
  `input_fingerprint()`.
- `hub.py` — hub client: cached index, list/search/import by id, publish, verify, benchmark, verify-pending.
- `hub_template/` — the hub repo (to be pushed as Kristiano55/tm_ai-brains): schema, Actions, tools, docs.
- `config.py` — `DEFAULTS`, `WEIGHTS` (reward weights: key -> (default, label, hint)), presets `LEAN`, `LINESIGHT`,
  `load()/coerce()/save()` (atomic), `reward_v` migration of old configs, `run_dir()`.
- `dashboard.py` + `dashboard.html` — stdlib HTTP server on 127.0.0.1:8765; starts/stops `tm_ai.py` as a subprocess,
  reads `runs/<run>/events.jsonl` incrementally; vanilla JS + canvas charts (no libraries). Has a frozen-training
  guard (restarts training if heartbeat is stale 150 s).
- `setup.bat` (pip install, CPU torch), `start_dashboard.bat`, `requirements.txt`.
- Folder layout: top level = the program (.py modules must stay there: saved models reference `ppo_ext`, cars start via `boot.py`) + `start_dashboard.bat`, `start_tick.bat`, `setup.bat`. Helper .bat files live in `scripts/` (they `cd` to the parent folder), plans + prompt notes in `docs/`, local backups in `old/` (git-ignored).
- `tests/tickgym.py` — **fake tickgym** for testing without Windows/TICK/the game (see Testing).

## One AI for every map (IQN; Kris asked 2026-12-23, freeze exception: "an AI that adapts to every map, universal AI")
- `run_type` "base" + `algo` "iqn" + `map_pool`: ONE network, replay and learner in `runs/_base/<base_name>/` (new_map.py: name
  "universal"), trained on all maps at once; reuses the PPO base's folders, `map_slug`, dashboard card and transfer test.
  Why: Sapphire_A's champion on Caelid without training got stuck after 9 m, it had learned its own route.
- `setup_cars` (IQN branch): every car goes round ALL maps (stride 1, search cars too) and moves on at a lap end after
  `iqn_buffer / (2 x maps)` steps (5,000..20,000; `rot["steps"]`, tests `TMAI_STAY`), so the replay always holds every map and maps
  with early crashes get as much driving as long ones. pnorm 0 (a metre and the time cost weigh the same everywhere).
- **Every map is opened once in TICK** (`cars.OpenMaps`, all cars that change maps, PPO too): TickOptimizer grew ~95 MB per opening and
  gave it back only much later (Kris's PC 2026-12-23: +1.3 GB after 11), closing the session didn't help. A car that leaves a map keeps
  its TICK session open; the next car (cfg `_sid`, `env.open_session`; ids are unsigned 64-bit) only connects (0.1 s instead of 4-10 s). One car per open
  session: the 64 snapshots belong to the session, not the gym (`TMEnv._drop_snapshots` on arrival and leaving). A car goes to the
  map with the fewest cars, of those to the one that waited longest (`OpenMaps.left`; until 2026-12-25 the next one in the list), never
  straight back to its own. Why: universal_2's log, 24 maps: a map's share of the 1M replay swung 0-11 %, some were gone for minutes.
  Simulated (24 maps, 7 cars, 11 open): 0-11 % -> 2.1-5.6 %, with 2M 3.2-5.4 %; costs 3.4 -> 4.4 map openings per minute (~2 % of the car time). With a car on every map (cars >= maps) they swap (`OpenMaps.swap`):
  the one whose stay is over gives its map free and waits (up to 10 s) for the next car that has done half its stay; ~1 % of the
  car time in a 3 h simulation. Until 2026-12-23 they never moved then: 7 cars on 7 maps, two maps had only the search cars. Testers share a car's session (no snapshots). `CarPool.close` closes them all. All maps stay open:
  fine for tens, not for hundreds. `TMEnv.close` now says when TICK refuses to close.
- **Limit of open maps** (2026-12-23, `cars.open_limit` -> `OpenMaps(limit)`): TICK takes ~0.18 GB per open map (measured), so with
  many maps only as many stay open as fit the free RAM at Start (after the replay and 4.5 GB for the rest, at least cars + 2); then the
  map nobody used for the longest time is closed. Logged "TICK keeps N of the M maps open". tests/test_universal.py.
  Measured on Kris's PC 2026-12-25 (no driving): 0.21 GB per open map, 24 open = 6.4 GB; 9 open + 60 changes levels off at ~4 GB after 15.
  A champion test marks its map as used for 2 min (`OpenMaps.any`), so it is closed last (until 2026-12-25 a test could lose its map: SESSION_UNKNOWN).
  Closed maps give nothing back while TICK is idle, only once it opens maps again. Simulated, 9 of 24 open: 4.3 openings per minute, ~7 % of the car time.
- **Driving time by need** (2026-12-25, `iqn_map_focus` 3.0, 0 = every map the same; all IQN base runs, read at start; `cars.MapFocus`; Kris:
  "do what's best for a universal AI", freeze exception): weight = 1 + focus x (what a map's last 80 no-random spawn laps miss, 0..1:
  not finished = 1, finished 0..20 % behind the record = 0..0.9; Kris 18:35: "fast times is priority"; Super Reactors always finished, 25 % slow),
  a new map 3 x (1 + focus) until it has had 1.5M steps. `OpenMaps.take`: fewest cars, then least steps / weight. Kept in `driving.json`
  ({map: [steps, "0379.."]}: 0 = not finished, 9 = record pace; first start of an older AI: laps from the end of events.jsonl). Why: 7 h of equal driving (3.9-4.5 % each) kept
  Basics / Drifting / Bobsleigh at 95-100 % but Red 0-12 % and Loops 2-15 %, and 3 new long maps would get 3/27. Idea: Prioritized Level Replay
  (arXiv 2010.03934, better on unseen Procgen levels). Simulated for 27 maps, 7 cars: Basics 1.8 %, Super Reactors 3.6 %, Red 3.8 %, a new map
  11.5 % (at most one car per map), ~3 instead of 4 map openings per minute; every map stays in the 2M memory (lowest 20-minute share 1.1 %). Never take
  a map out of the list to train another one: it would leave the memory after ~20 min and be forgotten. Not proven on real maps.
- **Every bend from the same side** (`iqn_mirror` true, NEW base runs + IQN v1 wide net; 2026-12-24; iqn.json `net.canon` = [recall,
  surf_more, grip]): `IQNNet` flips a moment left-right (`env.mirror_inputs`: perm + sign for all inputs) when the line 10..150 m ahead
  (`TMEnv.path_x`, sum of the sideways places) goes to the -x side, and flips the steering of its answer back. Left and right bends are one
  thing to learn; exact symmetry, no training needed for it. The weights and files are the same as without (buffers not saved).
  Why: 0 of 8 maps it never trained on were finished. A new input must be added to `mirror_inputs`; tests/test_mirror.py compares it
  with a really mirrored world and checks all outputs. TICK drives left and right alike (checked in the real game 2026-12-23).
  Runs from before (`net` without canon) keep learning half of every batch mirrored instead (`st["mirror"]`).
  A run from before can switch: training stopped, iqn.json `net.canon` = [recall, surf_more, grip], start (universal_2 did on 2026-12-24;
  on the 2D test tracks 87 / 65 % of known / new tracks finished after a switch halfway, 80 / 54 % without; 3 seeds, better in 2, worse in 1).
- Per map (`maps/<slug>/`): line, ghost, champion.pt/.txt, start points, curriculum, sections, hit ramp, own line, target check,
  loss map (`watchers(slug)` in iqn.train; messages start with the map name: `common.about`). Tests: one map per test in turn,
  only maps finished once; no rollback. Off, because they judge or change the one network by one map's times: collapse guard,
  adaptive rewards, stop at PB. rewards.json / iqn.json once in the base folder.
- **Going back** (2026-12-24, `iqn.keep_state`, all IQN runs): no rollback here, so latest.pt is copied to
  `states/latest_XXXXM.pt` per million steps (newest 24). Go back = training stopped, copy one over latest.pt.
- **A map TICK refuses** (TickError with a status, e.g. "map-invalid" after a game update) is left out until the next start
  (`OpenMaps.refused`); TICK not running (status 0) still stops with the usual message. Until 2026-12-24 it stopped the training,
  and so did one lost connection (KeyError 'map' in the lap's info).
- **Early phase per map** (2026-12-24, `iqn.per_map`, `_sched_x`, iqn.json `sched_x` = maps in the list at the first start; NEW base runs,
  missing = 1 = old behaviour): LR, random actions, Boltzmann, PER beta, gamma, mini-race growth and the blow-up guard's start count
  steps / maps. Before, all maps together used up the early phase (LR 1e-3 -> 5e-5 and epsilon -> 3 % at 3M steps) = 0.43M steps on
  each of 7 maps. Evidence: Drifting alone from zero slid after ~2.6M steps (ast.sl 0.10, median 15.88; champion 15.491 at 3.8M); the
  all-maps AI with the same driving on that map did not (0.006, 17.01). Other differences exist (mirrored maps, replay shared by 7
  maps), so not proven. 7 maps: LR reaches 5e-5 at 21M steps (~5 h): compare per map, not per hour. Maps added later don't stretch it.
- **First drive** (`iqn.first_drives` -> `transfer()`): a map that is new in the pool is driven best of 3 BEFORE any training on it
  = the score for "adapts to a map it never saw"; `transfers.json`, dashboard "First drives without training".
- Input `track_fraction` is always 0 here (and in transfer tests): it could be used to learn each route by heart.
- new_map.py takes one or more TMX IDs (only Enter: just the maps that are there) and adds them to the pool without asking anything; the first time the pool also gets every map
  a run was trained on that still has its map + record file (`trained_maps`, fastest record, exact ms from pb_trace.json). It sets algo iqn, run type base, and
  a fresh run name for "One map". Play champion = the map in Settings when it is in the pool, else the first (`play_entry`).
- `python tests/bench_unseen.py <maps.json> <run folder> ... [--every 2]` (real game, training stopped): every saved state drives maps the
  AI never trained on, 3 tries each (13 states x 8 maps: 100 s on Kris's PC). Why: 24 tries of one state say little (5 of 24 at one state,
  0 at the next). universal_2, 2026-12-24: 18-24M steps 15 of 96 tries finished, 26-32M 7 of 96, 34-42M (after the one-bend switch at
  33.1M) 9 of 120: slowly worse with more driving on the same 7 maps, no jump at the switch.
- A new map in the pool vs a run from zero (Caelid, 2026-12-24, one run each): 54.2 champion after 178 laps vs 2,234 (caelid_from_zero),
  but by the clock the run from zero wins, all 7 cars drive that map: 46.755 vs 50.170 after 20 min.
- A run on one map can start from it: `iqn_warm_run` = its name (not proven to help).
- A NEW list of maps can start from it too (2026-12-25): new `base_name` + `iqn_warm_run` = the old AI's name. Same rules as "New IQN run from
  another run" (starts at step 3M, own replay, dead inputs neutral); the old AI's folder is only read. Any other name there = from zero.
- Not proven on real maps. Expect slower per map than an AI for that map alone; 8 maps is few (OpenAI Procgen: 500-1,000 levels
  before agents cope with new ones). Judge by first drives of new maps, not by the champions. Test: tests/test_universal.py.

## Base driver (PPO) `runs/_base/<base_name>/`
- `run_type` "base" + `map_pool` ([{map, pb_file, pb_seconds}], dashboard: one line per map "path | PB file | PB s").
  Base folder: latest.zip, vecnorm.pkl (one shared reward scaling), levels.json, tester_base.zip, events.jsonl (laps +
  tests tagged `map`), status.json, `base.json` (`base_id` uuid, maps). Per map `maps/<slug>/` (`map_slug` = file name +
  path hash): everything of a normal run folder (line, ghost, PB trace, mid-starts, best.json + champion.zip/.txt,
  sections, best runs). `setup_cars`: car i -> map i (`CarPool` specs); with more maps than cars each car rotates
  itself (`car_worker` rot: + `envs` maps every `pool_rotate_laps` laps). Tester: one map per test, round-robin, no
  rollback; trackers + stuck hints per map. Play champion = first pool map's champion.
- Map-neutral progress: `_pnorm` = `progress_norm_m` (1000) in base runs and runs started from a base:
  `pscale = clip(1000 / line length, 0.2, 5)` on progress + give-up cost. Finish/checkpoint bonuses unchanged. Inputs are
  map-neutral (all car-frame / relative / per-lap fractions / shared surface vocabulary; no absolute positions or race time).
- New run from base: `base_from` in a map run without latest.zip -> copies latest.zip + vecnorm.pkl + levels.json
  (`migrate()` converts an older layout), writes `runs/<run>/base.json` {base_name, base_id, base_steps}.
- No forgetting: `pool_cars` (default 1) cars of a map run drive the pool maps (`runs/<run>/pool/<slug>/`, line/ghost
  seeded from the base's map folder); their laps carry `pool: 1` and are ignored by stats, trackers, dashboard.
- Transfer score: `python tm_ai.py transfer --map <path> [--pb file]` (dashboard button): base latest.zip, best of 3, no
  learning, folder `transfer/<slug>/`; result in `transfers.json` (time or end reason, checkpoint, x/z, share of lap).

## Brain packs + hub (data only, nothing from a pack is ever executed)
- Pack zip `<pack_id>.tmbrain.zip`: manifest.json (pack_format 1, pack_id `<author>-<8 hex>`, kind map|base, code
  version, input fingerprint, base_id, lineage, maps by UID with claimed champion/best times + PB/WR, sha256 of every
  file), model.json + model.npz (policy weights, plain float arrays), vecnorm.json, materials.json, per map
  `maps/<uid>/` champion.txt + best.txt (TICK input files of the claims), centerline/profile .npy/.json, sections.json.
- packcheck rules: only .json .txt .npz .npy .md; no absolute paths / `..` / symlinks / encryption; pickle, exe, ELF,
  script and zip magic rejected by content; npy/npz loaded with allow_pickle=False, no object dtype; size, member
  count and compression-ratio limits; every file listed in the manifest with matching sha256.
- Map identity: `session.info.map.map_uid`; TMEnv writes `map_info.json` per run and `runs/_maps.json` (uid -> path),
  used by verify/benchmark (also `--map UID=PATH`, or the `maps_folder` setting by file name, confirmed by UID).
- verify: replay each claimed TICK input file (`trace_record`, exact ms must match), then the pack's driver best-of-3
  with seeds None/1000/1001 on the pack's line/ghost; verdict verified only if all replays match and it finishes.
  Output `runs/_hub/verifications/<id>.json` with `digest` (sha256 of canonical JSON) + `signed_off`; opens GitHub's
  pre-filled new-file page `verifications/<id>/<user>.json`. `--benchmark` adds the benchmark score (in the digest).
- benchmark: hub benchmark.json maps (uid, name, par_ms); per map 100 x par/time (max 150), no finish 50 x share of
  lap, missing map 0; score = average over all maps.
- publish: export + sha256/size + `packs/<id>.json` entry (status unverified) -> opens the release page of the user's
  fork (tag `pack-<id>`, attach the zip) and the pre-filled new-file page (GitHub makes the PR). With `github_token`
  the release asset is uploaded via the API. The dashboard masks the token ("********" keeps the saved one).
- Hub repo: one PR = one file (`packs/<id>.json` or `verifications/<id>/<user>.json`); `validate.yml` runs
  `tools/validate_pr.py` from main (pull_request_target; PR files read as data only). `build.yml` runs
  `tools/build_index.py` -> index.json (committed) + Pages leaderboard. Status: verified/failed only from a
  verifiers.txt user's file with matching sha256 + digest; quarantined by an open `report` issue "Report: <id>" newer
  than the last verification; votes = 👍 on a `vote` issue "Vote: <id>". compat.json lists accepted fingerprints:
  ADD the new fingerprint there whenever the input layout changes (and bump CODE_VERSION).
- Dashboard Hub tab: cached index (`runs/_hub/index.json`, Refresh), filters map / verified / same lineage / min
  benchmark, sort verified / vs WR / benchmark / votes, Import (runs `tm_ai.py hub import`), Report (pre-filled
  issue), "Verify pending packs" for verifiers. Hub jobs log to `runs/_hub/hub.log`.
- Pack combine (merging packs) is NOT implemented here (the brain-pack prompt was never pushed to this repo).

## Runs never reset by accident
- Run names: `config.run_key()` ignores spaces, '-', '_' and case; `run_dir()` -> `find_run()` maps the name to an
  existing folder with the same key (exact name wins, else the most recently trained; colliding folders are kept and
  `RUN_WARNINGS` is logged + shown on the dashboard).
- `start_conflict(cfg)`: the chosen run has no model but another run on the same map (UID via `runs/_maps.json`, or
  path) has one -> CLI `train` refuses (exit 2, lists the runs) unless `--new` or `--run NAME`; dashboard /api/start
  answers 409 + choice -> modal "Continue <run>" / "Start a new run from scratch" (`--new`; with `iqn_warm_run`: from that AI, `config.warm_name`). The freeze-guard restart
  passes `--new` (same run). Settings: run name = combo box (datalist of `list_runs()`: map, champion, steps, last
  trained); changing the map pre-selects its newest run.
- Resume: latest.zip, else champion.zip (missing or unloadable latest.zip) with a loud notice; Resume off / layout
  conversion failed / unloadable model -> "STARTING FROM SCRATCH because ..." in the log, in the start event
  (`notice`) and as a dashboard banner. IQN: champion.pt when latest.pt is missing.

## Run folder `runs/<run>/`
`events.jsonl` (k = start | lap | test | upd | rb | prof | stop; prof = 5-min "where the time goes"), `status.json` (heartbeat), `train.log`, `best.json`
(champion_ms, first_test_ms, champion_seed), `champion.zip|.pt`, `champion.txt` (TICK input), `best_run.txt/.json`
(fastest finished full lap of any kind), `last_test.txt`, `play.txt`, `centerline.npy/.json` (reference line),
`profile.npy/.json` (ghost: arc length -> race tick), `sections.json` (per-section fail outcomes, rate, target mode),
`sec_best_<k>.npy` (fastest drive through section k, any lap), `hit_ramp.json` (wall-hit ramp factor), `hang.txt` (stack dumps of hangs), `champ_trace.npy`, `champion_actions.json` (for mid-starts),
`pb_trace.npy/.json` (traced PB), `best_trace.npy`, `latest.zip|.pt`, `vecnorm.pkl` (PPO reward scaling),
`bench.json` (car-count benchmark), `levels.json` (steering levels + obs layout, for checkpoint conversion), `tester_base.zip` (PPO network layout
  for the test process, rewritten each start), `STOP` / `ROLLBACK` flag files, `replay.bin` (IQN, only between a
  Stop and the next Start: the driving memory, up to 2 GB).

## Key design decisions (and why)
- **Analog steering** (`analog_steer`, default true, PPO only; IQN prints "Analog steering is PPO-only" and keeps
  levels): action = Box [steer -1..1, mode]; `AnalogPolicy` (ppo_ext) + `HybridDist`: Categorical mode x tanh-Gaussian
  steer (log_prob with tanh correction, |a| clamped 0.999 = still 127). Steer mean u = atanh(sum softmax(level logits /
  0.01) x level/127) + `steer_res` (init 0), so action_net keeps the 21+modes layout and old runs convert by copy
  (fake run: identical deterministic lap). Learnable `log_std` from 6/127, capped by the `decay_steps` halving (min
  10 %); upd events log `sstd` (dashboard). Sent/exported steer = round(a x 127) (`steer_value`). levels.json
  `policy` "analog1" (off -> "priv1", converts back). SIL stores float actions (`analog` flag in sil.npz, old
  level indices converted on load). `run_episode` drives the way the model was trained; VecNormalize.load gets the
  current action space; IQN warm start maps an analog champion to the nearest level; packs store `analog` +
  `steer_levels` in model.json.
- **Neutral fresh start** (`make_model(fresh=True)`, new PPO runs only): throttle logits biased `MODE_BIAS`
  (gas 64 %, coast 23 %, brake 9 %, gas+brake 3 %; before: uniform = brake held half the time -> crawl -> "stuck"),
  analog steer level logits exactly 0 (mean = straight) at `steer_t` 1.0 (before: near-random logits / 0.01 = jumps
  between random levels, often full lock). Conversions from levels use `steer_hard` (value = the old argmax level
  exactly, soft-expectation gradient at T 0.1): first actions identical even where old logits are nearly tied.
  Analog runs converted earlier keep soft T 0.01 (`steer_t`/`steer_hard` are policy kwargs; packs store them).
- **Tick-rate change:** levels.json stores `ticks` (else the last start event's cfg); a different ticks_per_step on
  resume resets VecNormalize's return stats (logged). The negative-driving warning names the 3 biggest costs.
- **Lap action stats** (`info["ast"]`, lap events `ast`): share per throttle mode, mean |steer|/127, full-lock share,
  mean speed, furthest progress m, and how the lap ended: `why` (stuck rule: "slow" < 1.5 m/s for 2 s / "no move"
  < 3 m in 2 s / "stall" on the line without progress / "no progress" < 5 m along the line in 4 s / "far"; timeouts:
  "lap limit"), `v_end`, `hits` (wall hits this lap), `off` (m off the line), `dp4` (m gained along the line in the
  last 4 s). `diag_metrics` (check / diagnose) summarises them for the stuck laps (`stuck_rules`, `stuck_v_end`,
  `stuck_with_wall_hit`).
- **Lap start point** (lap events `s0`, PPO + IQN, view only): m along the line where the lap started (0 = spawn;
  `TMEnv.start_s` set in reset(), lap info `start_s`). tests/test_start_s.py.
- **`python tm_ai.py check [map] [--pb file]`** (~3 min, real game): PASS / FAIL per line -> `runs/_check/check.json`
  (exit 1 if anything failed): car accelerates, forward speed, up vector, lidar hits, route/checkpoints (+ dropped start
  block), wheel surface ids (+ INFO: missing telemetry fields), determinism (a scripted drive twice = same finish /
  tick / position), Play champion = champion time +-0.01 s (`replay_champion` of this map's run with a recorded
  champion; SKIP if none), then 120 s fresh PPO (`run_trial` -> runs/check_fresh): laps past checkpoint 1, driving
  reward > 0 (+ break-even speed). `TMAI_CHECK_S` = training seconds (tests: 20).
- **`python tm_ai.py diagnose [map] [--pb file] [--min 4]`** (dashboard "Diagnose PPO"): fresh PPO trials
  `runs/diag_a..d` (deleted before each): a levels+3 modes, b analog+3, c levels+gas+brake, d analog+gas+brake. Each trial: own config file via `TMAI_CONFIG` (config.py
  CONFIG_PATH override, inherited by cars), subprocess `train --new --run diag_x`, STOP after the trial time (counted
  from the first event). Report table + verdict (feature "breaks" = worse in both A/B pairs) -> `runs/_diag/diagnose.json`,
  trial logs `runs/_diag/diag_x.log`. `TMAI_DIAG_S` = trial seconds (tests).
- **IQN layout:** `iqn_gas_brake` (false) 4th mode, `iqn_steer_levels` 21/31/41 (`steer_levels(n)`, same curve; 21 =
  the old set). New IQN runs only: `iqn.layout_cfg` keeps an existing run's layout from iqn.json (`levels`, `modes`;
  older files = 21 x 3), passes `_iqn_levels`/`_iqn_modes` to the cars; `iqn.NM` = modes for `act_index`.
- **Actions (analog_steer off / IQN):** 21 progressive steering levels (fine near centre) x {gas, coast, brake, gas+brake} (`gas_brake`,
  PPO only; IQN keeps 3). `GAS`/`BRAKE` mode sets + `MODE_VEC` (last-action inputs: gas+brake = [1,0,1], layout
  unchanged) everywhere (steps, mid-start replays). Conversion: new logit = brake logit - 3 (same argmax); `ticks_per_step` 5 (50 ms)
  default, 3 (30 ms) possible. Per-step costs scale with `tf = ticks/5` so they mean the same per second.
- **Observations** (564 non-lidar [+ 16 recall] [+ 238 material page 2] [+ 256 depth picture] + 41 lidar): car-frame velocity/rotation/up, wheels, steer/gear, last actions, route
  lookahead, 41 extras (effects/runtime/ghost/line offset), track preview (10 pts), short history (5 steps),
  40-point 3D line preview every 10 m (Linesight), 3 older actions, lidar (32 fan + 4 down + 5 up).
  All route points of a step are interpolated in one batch (`_route_points`, `to_car_frame_many`): ~5x faster obs.
  **New features must be appended at the end of the non-lidar block** so `migrate()` / `widen_columns()` can
  convert old PPO checkpoints (new input weights start at 0 = same behaviour). IQN checkpoints don't convert.
- **Input normalisation** (`obs_norm`, default on, PPO + IQN): `ppo_ext.ObsNorm` = buffers mean/var/count/active INSIDE
  the network (PrivPolicy.obs_norm before the features; IQNNet.norm on obs + time-left), so it is saved with the run
  and travels with EMA/tester weights, IQN's flat weight copies, packs (+ surface remap of mean/var) and the IQN warm
  start. (x - mean) / max(std, 0.1), clipped +-5; pass-through (exact raw inputs) until the first update. Models /
  checkpoints / packs from before get identity stats with count = `ObsNorm.PRIOR` (2e5) via `norm_keys_missing`
  (PrivPolicy.load_state_dict override, `iqn.load_net`): identical behaviour on resume (byte-identical probe), stats
  blend in slowly. PPO: rollout obs stashed at rollout end, applied at the next rollout START (stats constant within
  collect + update); EMA copies the stats exactly. IQN: learner updates from the replay batch every `NORM_EVERY` (10)
  updates, tgt gets the same stats.
- **IQN exploitation laps** (`iqn_greedy_share` 0.2 for NEW IQN runs, iqn.json `greedy`; runs from before keep 0):
  that share of training laps (global lap counter, so round-robin over the cars; `next_greedy`) drives pure argmax:
  no epsilon, no Boltzmann (`choose(greedy=...)`). They go into the replay and count for best_run / sections like any
  lap. Lap events carry `greedy: 1` and `rnd` (random / Boltzmann actions this lap, 0 on greedy laps); the 5-min
  profile adds "exploitation laps: N, X % finished, best Y s"; the dashboard lap chart draws them green
  ("No-random laps", `glaps`). Champion tests unchanged.
- **IQN resume refill** (`iqn_resume_fill` 100000, 0 = off): after any resume (latest.pt/prev/champion.pt) the learner
  waits until the replay holds min(fill, iqn_buffer) experiences (`learn_ready`; cars drive the loaded net, latest.pt
  still saved), then sets ctr[1] = (steps - WARMUP) * reuse (no catch-up burst). Why: caelid_7/10 got worse after
  resumes (learning at reuse x16 on a tiny one-policy replay). The 5-min "learner is the limit" warning skips refill.
- **Driving memory over a restart** (2026-12-24, all IQN runs, no setting): Stop writes the replay to `replay.bin` (`SharedReplay.save`,
  oldest first; needs its size + 5 GB free disk), the next start loads it before the cars drive (`load_memory`; newest rows that fit)
  and deletes it, so the refill above ends at once. Not used, with one line why: `replay_meta` differs (inputs, actions, steps per sample,
  ms per step, reward weights) or > 300k steps from the loaded network. Raise its `format` when an input's meaning changes. tests/test_replay_file.py.
- **Replay vs RAM** (`replay_fit`, all IQN runs): before the shared replay is made, its size (`replay_bytes`: 0.77 KB per experience at 863 inputs) is checked against free RAM minus `REPLAY_HEADROOM_GB` 1 (cars already run); too big -> shrunk, never below min(asked, `REPLAY_FLOOR` 300k) (a 3 GB headroom shrank caelid_11's resume to 100k with 2.2 GB free and it collapsed in 20 min) with a message; the size + GB is logged. caelid runs plateaued after ~2 h on a 300k replay (~4 min of driving); Kris has 16 GB and allows ~8 GB, so caelid used 1.2M (~3 GB, before every observation was stored once).
- **Replay bits** (`BitObs`, `bit_cols`; 2026-12-23): the 0/1 surface one-hots (544 of 863 inputs) take 1 bit each in the shared
  replay, same values out: 600k experiences 2.1 -> 0.9 GB, +0.5 ms per update. A new on/off input can join `bit_cols`.
- **Every observation once** (`SharedReplay`, 2026-12-25, Kris asked for more memory in the same RAM): it was stored twice, as the start of one
  experience and as the end of the one 3 steps earlier. Now `f` / `b` hold the observations and `at` / `at2` say where the two of an
  experience are: 1,449 -> 773 bytes, 2M experiences = 1.55 GB, same values out, same time per batch. `add` recognises an observation by the
  array object (`RECENT`); room for 5 % more observations than experiences (`n_frames`; lap and search try ends: 3-4 % in fake training). When
  that is not enough the oldest experiences go early (priority 0 copies of the newest), never a wrong read. replay.bin from before is
  refused ("other settings: rows") = one refill. The bigger memory doesn't add learning (GPU limit), it only covers more driving.
- **IQN line bursts** (`iqn_burst` 0.5, 0 = off = old behaviour, picked up on resume): `Bursts` (owned by train,
  `choose(bursts=, rows=)`) spends that share of epsilon as 6-20 step runs steering a constant 2..levels/5 levels off
  the argmax (argmax throttle; 20 % hold a random GAS_P mode); single random actions get eps*(1-share). Normal laps
  only (not greedy / risk rows); burst steps count as rnd + cut the n-step return; a lap end ends the burst.
- **Slide tries** (`iqn_slide_starts` 0.3, `iqn.Slides`; all IQN runs, read at start; 2026-12-23, Kris: "it never drifts"): that share
  of the practice starts (not greedy laps, not search cars) begins with strong steering held with gas+brake / brake for 4-20 steps,
  then gas. The rewards already pay for the ghost's drifts on "Drifting" (9.31 vs 7.13 over 7 s), but the network held gas+brake on
  1 % of steps and never for the needed ~0.8 s. Measured in TICK (tests/bench_slides.py, no training): tries from its own
  driving beat it in 0.3 % on Drifting (so not there), from the ghost's states around its slides in 4 %. Lap events `slide: 1`;
  `ast.sl` = share of the lap sliding > 5 degrees on the ground: judge by that and the times on Drifting. Not proven in training.
  A start in the air waits up to 2 s for the landing (2026-12-24: on Loops only 2 of 437 practice starts got a try, 30 % on Drifting).
  Not on gain or pace laps (`TMEnv.no_slide`, 2026-12-26): they are there for the record's speed; 0 of 118 pace laps passed with a try, 22 % without.
- **IQN risk laps** (`iqn_risk_laps` 0.25, iqn + iqn2, picked up on resume, 0 = off): that share of the NON-greedy
  training laps (round-robin, `next_risk`) picks every action by the mean of the upper half of the predicted outcomes
  (`net.q(lo=RISK_LO)` = taus 0.5..1; still epsilon / Boltzmann). Why: caelid_6 at 3 h explored almost nothing:
  eps 0.01 + Boltzmann 3 % at `TAU_B` 0.01 (measured Q gap to the 2nd action median 0.038 -> Boltzmann differs from
  argmax on 15 % of its picks) = ~1.4 % of steps off-policy, each one 50 ms; champion 47.64 vs the sum of its own best
  sectors 44.72 (S1 4.49 from the spawn vs 5.19 in the champion). A whole lap that trusts the good outcomes commits
  to faster lines. Lap events `risk: 1`, 5-min profile "risk laps (best-half outcomes): N, X % finished, best".
  Champion tests unchanged (risk-neutral argmax). Test `risk_laps_pick_by_best_outcomes` + smoke share check.
- **IQN smoothed driver** (`iqn_ema` 0.998, 0 = off, all IQN runs incl. resumed): the learner keeps `ema`, an EMA of
  net's float params updated after every learn_step (`iqn.ema_update`); buffers (norm stats) copied at publish. publish()
  writes the EMA into the shared weights, so cars, tests and champion.pt use it. latest.pt has "ema" (missing = from net);
  rollback resets it to the champion.
  Off on universal_2 on purpose (2026-12-24, 2D test tracks, last quarter, known / new tracks finished): on from the start 93 / 69 %
  against 70 / 46 % without (2 seeds), but switched on halfway in a running AI 85 / 65 % against 94 / 70 % without (2 seeds).
- **IQN blow-up guard** (`iqn_blowup_guard`, default on, all IQN runs): learner_proc averages the loss over 700-update
  windows, only after 2M steps (the early loss swing is normal: caelid_9 too); `iqn.blowup` (window > max(2.2 x median
  of the last 60 healthy windows, 0.5), after 10; checked on caelid_9/10/11 upd events: no false alarm, catches caelid_12
  at 0.92 and caelid_11's 100k-replay resume) -> restore the older of two CPU snapshots (net/tgt/opt/ema, one per 30
  healthy windows ~10 min), new baseline after it, clip PER priorities to 1, halve `st["lr_scale"]`
  (floor 0.125, not saved: a resume is back at 1), at most once per 20 min. caelid_12 blew up twice (loss 0.7 -> 21.8;
  0.4 -> 2.5). PER new-sample priority `pm[0]` decays x0.999 per update instead of keeping the all-time max.
- **IQN prioritized replay** (`iqn_per`, default on, NEW IQN runs only: iqn.json `per`; runs from before keep
  uniform): replay field `p` (= (|TD| + 1e-3)^0.6, new samples get the max `pm`), stratified sampling over a cumsum
  refreshed every 10 updates (`per_sample`), IS weights (n P)^-beta / max with beta 0.4 -> 1 over 3M steps
  (`PER_BETA`), per-sample quantile loss weighted. Logged at learner start.
- **Mid-start focus** (`start_focus` 0.5): `_pick_start` p = (1 - f)/n + f x mean(normalised fails, normalised
  `tloss`); `tloss` = smoothed seconds lost to the ghost between consecutive start points (`_track_loss`, per car).
  With sections.json rates, half of the focus goes to `_start_rates`: per start (failure rate)^2 of the worst section
  between it and the next start point (sorted by `s`). caelid_3 (section 9 = CP9 -> finish failing 99 %, its start
  2.8 s before CP9): that start's share 29 % -> 39 % of mid-starts (test `starts_focus_failing_section`).
  With a PB (`has_pb`), `tloss` is measured against the PB's pace on the current line (`_load_pbprof`, `_loss_phi`),
  not the champion's: where the champion is slow vs the PB, that stretch's start gets practice (test
  `tests/test_starts_pb.py`). Without a PB: the ghost, as before. Rewards, obs and lap cuts are unchanged.
- **Practice where the record gains speed** (2026-12-25, IQN v1 with a `pb_file` + a champion, no setting; Kris: "it's so slow because it has
  shortcuts", "fast times is priority"): half of the practice starts (`GAIN_P`) go to the PB's start points right before the PB gains speed on the
  champion (`_gain_starts`: time the champion loses in the next 100 m, where that grows), without start shake or slide try; lap events `gain: 1`. A PB shorter than ~31 x 2 s gets extra
  start points every 0.5 s (`FINE_S`, `st["fine"]`), used by these and by the failure / time-loss picks, not by the curriculum (its steps would
  shrink). Why: Super Reactors, 13.537 vs 10.832: same road, but the record gets all wheels off the road with the reactor on (240 -> 734 km/h
  in 0.8 s, 2.1-2.9 s into the lap). 3,485 laps never found it, start points were ~2 s apart, pace practice never got below 982 m, and the
  shake's steering loses it in 19 of 24 tries from 2.1 s. In TICK full gas + straight from the record's state at 2.1 s is enough.
  Reactors and the end of Red look alike. tests/test_starts_pb.py.
  Super Reactors alone from universal_2, 12 min with / without it (one run each): push in 158 of 521 gain laps against 46 of 996 practice laps,
  rising; 0 spawn laps with it, champion 13.501 / 13.500, best practice lap with it 11.630. Not proven to give faster laps.
- **Backward curriculum** (`curriculum_p` 0.3, 0 = off; IQN v1 + v2, all runs incl. resumed, read at start; 2026-12-21,
  Kris chose it from the frontier-lab review; OpenAI "Learning Montezuma's Revenge from a single demonstration"):
  `env.Curriculum` (main process, fed like SectionTracker, search laps excluded): wall = first checkpoint that < 30 %
  of the last 200 spawn laps (>= 50) get past (none when >= 30 % finish); held `WAIT_S` 600 s (`TMAI_CUR_WAIT_S` in
  tests) -> curriculum.json {cp, s, back}. Cars (`_read_cur`, `_cur_pick`): of the laps that would start at the spawn
  (not mid-starts, not spawn-forced greedy laps; same single random draw, so off = old behaviour), curriculum_p start at
  the last start point with taken < cp and s <= spot (s None = right before the wall); none fits = the spawn. Lap info /
  events `cur: 1` (+ `cur_cp`, `cur_s` = the start point's m before the shake, 0 = spawn; a lost snapshot is not a
  curriculum lap). 30 % of 20 laps get past the wall (`PASS`; 50 % until 2026-12-24: Loops hovered around one spot for 3 h with
  42-52 % there and 5-24 % just behind it; the paper uses 20 %) -> spot = median `cur_s` of those that got through - 1 (min jumped
  202 -> 54 -> 1 m on Sapphire_A; max only crept 1-6 m a time with many maps, where every map change makes new start points: Loops 1438 ->
  1388 m in 85 min, braking point 1344 m, never reached; 2026-12-23; previous spot pushed on `back`; stops at the spawn); < 10 % of 60 -> pop back one point. A resume keeps the saved wall + spot (until 50 spawn
  laps say otherwise). Needs start points (PB file, champion or frontier; built even with `iqn_mid_start_p` 0).
  Logs "Curriculum: ...", events k=curriculum what=wall/back/forward. tests/test_curriculum.py.
- **Pace practice (2026-12-23, same setting `curriculum_p`, runs with a `pb_file`):** when no wall is left (>= 30 % of the
  spawn laps finish), `Curriculum` walks back from the FINISH (cp = `BIG`): those laps start at the PB's own states only
  (`st["pb"]`) and count when they finish within `PACE_MS` (400) of the PB; its spot is kept as `pace` in curriculum.json
  while a wall is active. Why: Sapphire_A finishes 76 % from right before the last jump at the PB's speed, but its own
  approach never brings that speed (14 of 250 jumps at >= 630 km/h finished).
- **Adaptive rewards (2026-12-23, Kris asked; freeze exception; `iqn_adapt` true, IQN with horizon "minirace" and only
  progress + time rewards, all runs incl. resumed, read at start; `rewards.Adapt`, tests/test_adapt.py):** compares the sum
  of the best sections of spawn laps (a section counts once the lap also got through the next one) with the PB and the
  champion. Speed missing -> `exit_s` up to 2 s: the car's last pace keeps paying that long after the end of the
  mini-race. Joining missing -> `fail_x` up to 3: crash cost factor, and practice starts judge time loss by the champion
  instead of the PB (`join`, `_loss_phi`). One step of 0.25 per 5 min from neutral (0 s, x1), kept in adapt.json; off =
  steps back to neutral. The learner applies both in `nstep_target` when it learns, so the replay never holds
  outdated rewards. Neutral = the old target exactly. The mean value (v) rises with exit_s: not a blow-up by itself.
  Logged "Adaptive rewards: ...", events k=adapt. Not proven on a real map; the fake fork test was inconclusive (too few
  updates to learn the fork with or without it).
- Lap events of spawn laps carry `cps` (race ms at each checkpoint, 50 ms resolution) + `cpv` (km/h there), for section times; every lap
  `car` (car number) and `ast.dy` (m above / below the line at the end).
- **Review fixes (2026-12-21, tests/test_review_fixes.py):** a TICK connection error while start points are built reconnects
  and builds them on the next lap. IQN resume from champion.pt takes its step count from the last upd event. Resume off
  moves latest.zip / latest.pt (+ iqn.json) to `latest.<date_time>.*`. config.json: BOM accepted, read retried; unreadable
  -> defaults + banner, kept as config.damaged.json at the next save. Dashboard: 403 for a foreign Host / Origin; Stop and
  the freeze guard use the run folder the training started with (`PROC["rd"]`), not the one now in Settings.
- **Privileged critic inputs** (PPO, `N_PRIV` = 6, AFTER the lidar): ghost time left, PB time left, m to next CP, m to
  finish, ghost gap, section failure rate. Actor sees 0 (`MaskedMlpExtractor`), so first actions stay identical.
- **Self-imitation** (`sil_weight` 0.1): top-20 finished full laps per map (obs f16, action, RAW reward) in
  `sil.npz` (run folder, never in packs). Returns use the current VecNormalize scale + per-step clip like PPO;
  loss -logp x max(R - V, 0) + 0.005 x adv^2. Being active on ~all samples early is normal (laps beat V).
- **Aux heads** (`aux_weight` 0.05, training only, on the actor latent): wall hit within 0.5 s, wheels grounded
  within 0.3 s (BCE), seconds to next CP /10 (MSE). Labels from `info["aux"]` per step (callback -> `aux_rows`).
  upd events carry `aux`, `sil`, `sil_act`, `sil_n`; shown under the value-loss card.
- `levels.json` also stores `modes`, `obs_dim`, `policy` ("priv1"); any difference -> `migrate()` converts.
- **Old `icing` / `on_ice` extras slots stay 0** (trained checkpoints have untrained weights there). Real ice inputs
  are in the surface block: per wheel `{fl,fr,rl,rr}_icing_state` + `_icing_blend`, front/rear icing grip scale - 1,
  `is_any_wheel_on_ice_or_snow`. selftest prints the raw values (summer map: 0, grip scales 1).
- **Surface block** (`_surface`, after the difficulty input; `N_SURF_IN` = 317): one-hot per wheel of
  `wheels.material_id` and of RUNTIME `{w}_surface_gameplay_id` (4x17 each), lidar `material_id` of the 4 down
  rays + 6 centre fan rays (`SURF_RAYS`, 10x17, zero when no hit), ice (11). Gameplay + ice need extra_obs.
- **Surface vocabulary** `runs/_materials.json` (shared by ALL runs, later base model / packs): separate
  "material" and "gameplay" maps id -> slot in order of first appearance, 16 slots + 16 = other; new ids are added
  under a lock file (`_materials.lock`) and logged. Never reorder or edit it. "material2" (added under the same lock)
  = the second material page of `surf_more` runs: only ids that are "other" on the first page get a slot there.
- **Rewards** are a dict per step (`r[...]`), summed; per-term averages are logged (`rb`) for the dashboard's
  reward breakdown. Lessons learned the hard way:
  - Giving up must never pay: stuck/off-zone cost `w_stuck/w_offzone + w_progress * remaining metres` (PPO); with
    IQN the remaining-metres part is skipped and IQN charges the time cost for the rest of the mini-race instead.
  - LINESIGHT preset is progress 0.03/m, time 0.06 per 50 ms (driving pays from ~40 m/s; Linesight's TMNF ratio
    0.01/m broke even at 120 m/s, so IQN on TM2020 got stuck at ~17 m/s).
  - Ghost reward only within `ghost_window_s` behind the ghost, otherwise slow laps learned to quit.
  - **Start block among the waypoints** ("Better Training - 14": 5873/5873 laps stuck ~8-30 m from the spawn,
    gas 22 %): the start block's waypoint group became "checkpoint 1", so progress was capped right after the spawn
    (fallback route and `cp_arc`), driving on paid nothing and the AI learned to stop. `map_targets()` drops groups
    tagged start (not start/finish) and, on one-lap maps, any group < `START_WP_M` (30 m) from the spawn; `cp_arc`
    now comes from the PB trace's own checkpoint crossings when pb_trace.npy exists. selftest prints the waypoint
    groups (+ tag) and what was dropped. IQN random actions favour gas (`iqn.GAS_P`: 70 % gas). Test:
    `python tests/test_start.py` (fake `TICKGYM_FAKE_STARTWP=<tag>` adds a start group at z=8; fresh PPO + IQN must
    hold gas > 60 % in the first 30 laps and get past the start).
  - **Progress off the target line** (the WR line can take a cut the AI doesn't): the matched arc length is clamped
    between the last taken and next checkpoint (`cp_arc`, waypoints mapped onto the line); > `NEAR_LINE` 15 m off,
    the line is re-acquired anywhere in that section. Progress already paid is `_s`: a skipped stretch is paid out at
    <= 5 m per step on top of the metres driven when the car rejoins further on, a backward jump costs once (-10 m max).
    Metres driven are always paid in full (`_paid_dp`, all runs, 2026-12-22): the old flat cap of 10 m per 50 ms step paid
    nothing above 200 m/s, or at any speed while a skipped stretch was paid out; Sapphire_A (PB 220-232 m/s) lifted there.
  - **Progress only on the line** (`progress_on_line_only`, default on, ALL runs incl. resumed, read at start, logged by
    `reward_notice`): while hypot(`off_line`, `off_dy`) > `NEAR_LINE` (15 m; horizontal distance after the re-acquire
    search + height difference to the matched line point) `dp` = 0 and `_s` is frozen both
    ways (TMEnv.step); `s` still feeds the inputs. Rejoin pays the skipped stretch at <= 5 m/step on top; > 15 m off for 4 s ends
    the lap "no progress" (also tests / verify; section fallback can't learn routes that far off). Saphire (2026-12-16):
    every lap skipped the PB's first left turn, dropped 11 m to a lower surface and was paid by projection 45-94 m off
    the line up to the CP1 clamp (3 of 24k spawn laps passed CP1). The detour fallback test needs it off.
    After that fix it found the vertical loophole: it dropped onto a road 19 m BELOW the PB road and crawled under it to
    right beneath CP1 (horizontally 4 m off = paid; 28k laps, CP1 never taken), hence `off_dy`.
    tests/test_on_line_only.py.
  - **End lap after a fall** (`fall_end_s` 1.0, 0 = off = old behaviour; all runs incl. resumed, read at start, logged by
    `reward_notice`): only while progress is held (`progress_on_line_only` on and the car > 15 m off the line), the car
    is more than `NEAR_LINE` below the matched line point (`off_dy_s`, signed) and a wheel touches the ground, `fall`
    counts ticks; airborne steps keep the count (bounces after landing don't restart it), anything else resets it.
    After fall_end_s the lap ends "stuck", why "fell", same give-up cost as stuck (IQN: end code 2). Why: after the height
    fix Saphire flew off the turn after the ramp onto a road 19 m below every lap and drove there ~4 s until "no
    progress": ending ~2.5 s sooner = ~1.4x more spawn laps through that turn per hour. The 3D-matched line point
    reads the full drop (fake ramp line: -19 m until ~5 m before the line itself descends). tests/test_fall_end.py.
  - **IQN lap cuts:** the stall rule (on the line, moving, no progress for 4 s) and "far off line" do NOT end IQN laps
    (they cut mini-races short); the car keeps paying the time cost each step. Standing still / < 3 m driven in 2 s
    still ends the lap "stuck" for both algorithms, and so does "no progress" (below).
  - **Stuck rule:** "<2 m along the line in 2 s" only if the car was within 15 m of the line the whole 2 s, and then
    only after 4 more seconds (`STALL_TICKS`) if the car still moves (line over a gap/wall it can't take); otherwise
    stuck = < 3 m actually driven in 2 s (sum of movements). Speed < 1.5 m/s for 2 s as before. "far off line" ends a
    lap after 8 s continuously > 40 m off. `StuckWatch` logs a hint when >80% of the last 200 laps end stuck at one spot.
    Separately (`_cp_check`): last 200 laps from the spawn (mid 0), none finished and >= 80 % ended with the same
    `cp` (any end reason) -> "Hint: N% of the last 200 laps from the start line ended before checkpoint cp+1 (median
    end x z) ..." (base runs: map prefix), once per 10 min, only after the watch is 15 min old. tests/test_stuck_cp.py.
  - **No progress** (`NP_TICKS` 400, `NP_M` 5, all algorithms, training + tests): paid line progress `_s` gains < 5 m
    over the last 4 s -> lap ends "stuck", why "no progress", same give-up cost as stuck (IQN: end code 2 = time cost
    for the rest of the mini-race). The window `s4` starts at the spawn / start point, so never in a lap's first 4 s
    (also after mid-track starts, whose race tick is already high). caelid_3: 377 timeouts after CP9 drove on ~36 m
    off the line at ~19 m/s with ~7 wall hits (none of the other rules fired) for ~15 s each, up to 70 s from a
    start point.
  - Laps are cut only against the AI's **own champion** pace (`champ_trace`), never before a champion exists.
  - A dense positive "while driving" reward is required for PPO; dashboard warns when it goes negative.
- **Reward simplification (reward_v 5):** Settings / DEFAULTS only have the minimal set (`config.WEIGHTS`): progress
  0.05, time 0.02, checkpoint 3, finish 50, give-up cost (stuck 20 / off-zone 20 + the remaining metres), plus the
  optional ghost (`ghost_weight`, 0 = off, + `ghost_window_s`) and wall hit (`w_hit`, 0 = off, + `w_hit_ramp`). Break-even
  speed = 20 x w_time / w_progress = 8 m/s at any tick rate (the "driving earns" warning prints it; fake minimal runs
  earn +0.14/step at 50 ms, +0.09 at 30 ms). The reward code still knows every older term (`config.ALL_TERMS`:
  guide, vcp/vsplit, finish_time, steer_smooth, crash, brake, coast, release, slip, wall, air, speed, novelty/known/
  focus), all 0 unless a run has frozen weights. Migration (first `config.load()` of a config with reward_v < 5):
  `freeze_legacy` writes every existing run with a model (runs/<run>, runs/_base/<base>) a `rewards.json` {preset
  "legacy", weights = all terms as that config meant them (`OLD_DEFAULTS` for missing keys) + `vcp_every_s`, `cov_len`,
  `cov_passes`}, then resets the kept weights to the minimal defaults for new runs. A config without reward_v (hand-
  written) counts as current. `common.run_rewards(run_dir)` finds rewards.json in the run folder or a parent (base
  maps, pool maps, transfer tests), used by TMEnv (W, VCP spacing, coverage stretch), live reload, Coverage, IQN's
  time cost, `break_even`. `reward_notice` logs at every start which weights a run uses and which legacy terms are on.
  Old minimal-preset runs keep their rewards.json too. Proof: the byte-identical probe on an old run with 13 legacy
  terms. Deleted (only reachable by removed settings): Settings rows of all legacy terms + vcp/coverage settings, the
  `reward_preset` setting + `freeze_preset` + `MINIMAL` + "Use minimal rewards" button, the `LEAN` preset + button,
  diagnose's novelty trial (e). Kept (old runs need them): all term code in rewards.py, VCPs, `Coverage` (now only
  created when the run's weights use novel/known/focus; `uses_coverage`).
- **Novelty -> speed focus (legacy term, rewards.json only):** `Coverage` in rewards.py, owned by `CarPool`; line cut into
  `cov_len` (25) m stretches; a lap counts stretch k only if it drove through all of it. known = 1 - exp(-passes /
  `cov_passes`). `novel` = progress x (w_novel x (1 - known) - w_known x wks x known); `focus` = ghost x w_focus x known.
- **Reward presets:** dashboard buttons "Linesight preset" and "Reset to minimal" fill the weights. Zero-weight terms
  are left out of the reward breakdown.
- **Dashboard + Discord with one AI for every map** (base runs; Kris 2026-12-23: "very messed up on multiple maps"): `Store.maps[slug]` =
  that map's laps / tests / targets with its own lap numbers; `build_state(slug)` fills every per-map field from it and `maps/<slug>/`,
  counters of the whole AI (laps, tests, steps, value) from the run. Page: map table on top, a click shows that map in all cards
  (localStorage `map`, `/api/state?map=`, `/api/inputs?map=`, Play champion too). Discord: one line per map; new champions of all
  maps together, at most every 5 min; a run's first champion is posted too. Test: tests/test_dashboard_maps.py.
- **Dashboard sections table:** target "AI route (faster)" (build_guide chose the AI's faster section, centerline.json
  `guide`) vs "AI route (fallback: N% fail)" vs "PB/WR" vs "its own line"; column "Fail rate (of laps reaching it)"
  ("of the last N laps reaching it", window 200); "reached by practice starts only" when no lap from the start line
  got there (sections.json `full` counts); bottom row "Best case (sum of AI bests)" vs the PB total.
- **Dashboard views (Kris-approved exception to the freeze; view only, never config or training; state in localStorage
  `tmai.*` via `vst()`):**
  - "Best inputs" card (below the Lap/reward cards, above the Log): the fastest saved lap (`best_run.txt`, time from
    `best_run.json`) and the champion (`champion.txt`, time from `best.json`): Copy (clipboard, textarea fallback),
    Download .txt, Expand. Text comes from `GET /api/inputs?run=<name>&which=best|champion` (text/plain, only these two
    files in the run folder, 404 when missing, base runs: `&map=<slug>`), fetched only while the card is open or on Copy.
  - Map "Where laps end": zoom (wheel / + / −, up to x60), drag to pan, double-click / Reset view, "full laps only",
    "Clear dots" (hides lap ends up to now by event time `ends[i][4]`; "Show all" undoes). Start (green square), CPs
    (blue, "CP1".."CPn") and finish (red square) from `map_marks()` (pb_trace, else champ_trace / best_trace: counter
    increments before the last row = CPs, first row = start, last row = finish; start == finish -> one half-green
    half-red "Start / Finish"); hover shows the name (`hoverPts` + `#tip`).
  - Lap chart: x-zoom on the lap axis (wheel / + / −), drag to scroll, double-click / Reset view, filter (all full laps /
    no-random laps / champion tests), Clear dots / Show all, hover = lap number, time (3 decimals), how it ended. The
    server sends the last 2000 finished full laps `[n, s, greedy, t]` (+ tests with `t`). Header: champion · PB · gap.
  - Training log: last 200 lines (`_tail`), red = warning / hint / STARTING FROM SCRATCH / out of memory / no finish /
    rolling back / error, green = NEW CHAMPION, purple = section switches; "warnings only"; auto-scroll pauses while
    scrolled up ("Jump to latest").
  - Low CPU: refresh every 5 s by default (header picker 2/5/10/30 s, page-only), polling stops while the page is
    hidden (`visibilitychange`), cards redraw only when their data changed (`changed()`), at most 2000 laps / 1500
    lap ends drawn. 20k-lap fake run, 60 s: visible server 0.4 -> 0.3 %, browser 2.1 -> 0.5 %; hidden 0.5 -> 0.0 %,
    2.3 -> 0.1 %.
  - Own window: `start_dashboard.bat` runs `dashboard.py --window` -> pywebview (WebView2; optional in
    requirements.txt, Windows only) else the browser. Closing the window never stops training; the server keeps
    running (and guarding training) until Ctrl+C. Started twice: the second one only opens the running dashboard
    (Windows let two servers share the port, each with its own freeze guard).
- **Lap-time chart markers:** G = ghost rebuilt (event k=target), S = section target switched (k=section); dashboard
  `targets` (lap number when it happened).
- **Own line once close to the PB** (`own_line_s` 2.0, 0 = never; PPO + IQN, runs with a `pb_file`): the target line,
  ghost, VCPs and mid-track starts follow the PB until the champion is within own_line_s of it; then `own_line.json`
  {on} and the WHOLE target is the champion's own lap (`build_own_line` from champ_trace), rebuilt with every new
  champion (`champion_ghost`). `own_line_update` (both testers after each test, and once at training start, so
  existing runs qualify on their next start, e.g. caelid 45.19 vs 44.05): back to the PB line (`build_guide`) when the
  champion is > own_line_s behind the PB (e.g. pb_seconds changed) or on a rollback while the test is slower than
  that, and then only again with a new champion (`blocked_champ`). TMEnv: `has_pb` + `own` (re-read every reset),
  `guide` = has_pb and not own (PB pull, PB mid-starts, guide ghost), mid-starts rebuild on a switch. Section fallback
  is off while on own line. Logged "Now using its own line (champion X s, PB Y s)" / "Back to the PB line (...)",
  events k=target what=own_line / pb_line (G marker), dashboard lap card "Line: its own (...)".
- **IQN horizon beyond the mini-race:** before, a sample whose mini-race ended inside its 3 steps (tau <= k) stopped
  there (no bootstrap): anything after the mini-race was worth 0, so IQN only optimised the next minirace_s (caelid:
  every section at PB pace, never trading "CP a bit later" for more exit speed). Now such a sample uses its full k
  steps and bootstraps from the target net at its final state with a FULL mini-race left (`trunc`, `left2`), so value
  continues past the mini-race, discounted by gamma (0.999/step = ~50 s at 50 ms; logged at start). The GAMMA ramp
  0.999 -> 1 is capped by `iqn_gamma_max` (0.999, `gamma_at`): caelid_3's mean predicted value climbed 7 -> 125 and
  value loss 9 -> 51 while laps got worse once gamma neared 1. No target bug found: lap limit = not terminal
  (`end_code` 0, bootstrapped), stuck / off-zone = 2, target net soft update 0.02 every 4 updates, n-step part in `nstep_target`.
  **Double-Q target** (`boot_z`): the online net picks the bootstrap action (own random taus), the target net values it
  with fresh taus. Before, the target net picked and valued with the SAME 8 taus: max over noisy estimates = upward
  bias; with 84 actions (caelid_5, iqn2_actions analog) v went 19 -> 346 in 30 min, value loss 16 -> 141, no finishes
  in 50 min (caelid_4 keys12: v 104, loss 20, 159 finishes per 10 min at the same time). Noise-only test: old 2.58,
  new -0.02 (true 0). Costs one extra online-net forward pass per update. 125 is about the true rest-of-lap return
  (~0.19 reward/step x ~1000-1400 steps / 2), so the values themselves are not wrong; with gamma 1 there is no
  discount to damp the max-operator bias over ~1400-step laps; the cap limits that (rerun to confirm). Failed races unchanged (time cost for the rest of the mini-race). `minirace_s` 1..15.
- `iqn_minirace_end_s` (default 8, 0 = off; new runs with horizon "minirace", stored as iqn.json `mr_end`, missing = old fixed H): the mini-race grows linearly from minirace_s to it between 3M and 6M steps (`MR_GROW`, `mr_len`); tau is sampled in the current H, time-left inputs are / H_max, the car acts with H/H_max. Lets the value see exit speed (caelid lost ~0.2 s in 2 places to a 5 s horizon). Fake fork
  test (`TICKGYM_FAKE_FORK=1`: tight branch 0.2 s sooner to z=500 but 30 % slower after): last third of 3 min, 61 %
  fast-exit laps vs 48 % with the old target. Lateral offset: progress paid and lap rules are identical with the line
  0 / 15 / 20 / 25 m to the side (no change needed).
- **IQN horizon = Linesight's (new IQN + IQN v2 runs, 2026-12-07):** the best caelid result (run `caelid`, 45.187 s,
  IQN v1) was trained BEFORE the "bootstrap past the mini-race" change (e395986, Nov 21); every run after it needed
  iqn_gamma_max + double-Q and stalled at 47.4+. Linesight (github.com/Linesight-RL/linesight,
  trackmania_rl/buffer_utilities.py `buffer_collate_function`) treats the end of the mini-race as TERMINAL. Setting
  `iqn_horizon` ("minirace" default / "bootstrap"; dashboard Advanced > More "Mini-race end (IQN)"): with "minirace"
  `nstep_target` stops at tau (no bootstrap when tau <= k) and `gamma_at` ignores iqn_gamma_max (ramp 0.999 -> 1, logged
  at start). Double-Q target kept. New runs also get, all stored in iqn.json (`horizon`, `cut`, `tleft`,
  `spawn_greedy`; missing = old behaviour, so caelid_6 etc. resume byte-identically: same first actions + targets):
  - **n-step cut at non-greedy actions** (Linesight discard_non_greedy_actions_in_nsteps): `choose(ng=...)` flags every
    action that is not the argmax; `collect` builds a sample with `cut_steps` = steps before the first non-greedy
    action after the sample's own step, bootstrapping from that state (end 0). Done at collection time, so the shared
    replay layout is unchanged.
  - **time-left oversampling** (`sample_tau`): elapsed = clip(|randint(-40+5, H+5)| - 5, 0) (Linesight
    oversample_long_term_steps 40 / maximum_term_steps 5): a full mini-race ahead 11/180, the next 30 steps 2/180.
  - **exploitation laps from the spawn**: the car resets by itself, so the main process decides each car's NEXT lap
    one lap ahead and sends `CarPool.control(i, {"spawn": bool})` (dict message, no reply) -> `env.spawn_next` skips the
    mid-track start. Fake run: 17 greedy laps, 0 mid-starts.
  - Exploration DEFAULTS (new configs only; saved config.json values are kept): iqn_eps_mid 0.1 at 300k steps,
    iqn_eps_end 0.03 at 3M (was 100k / 1M).
  Fake fork test (TICKGYM_FAKE_FORK=1, 3 min, 2 cars, fast exit = finish < 15 s): minirace 43 % fast-exit laps in the
  last third, best test 13.75 s (wide branch); bootstrap 11 %, best test 16.2 s (tight branch). Tests in
  tests/test_iqn2.py: horizon_minirace_terminal, nongreedy_cut, time_left_sampling, linesight_rules_new_runs_only,
  greedy_laps_start_at_spawn.
- **IQN v1 upgrades for new runs (2026-12-08, after caelid_7 flatlined: 65 tests after the resume, none beat 46.345):**
  the only good IQN run (caelid 45.187) used the Linesight rewards (progress 0.03, time 0.06, no bonuses); caelid_7
  used the PPO Settings weights (checkpoint 3, finish 50, stuck/off-zone 20): value loss 5.9 at v 37 vs 0.17 at v 6.
  - `iqn_rewards` ("linesight" default / "settings"): `iqn.freeze_iqn_rewards` writes rewards.json preset
    "iqn_linesight" (config.LINESIGHT, all else 0) for a NEW IQN v1 run (no model, or resume off); existing runs and
    rewards.json files are never touched. `reward_notice` skips the finish-bonus and break-even warnings for it. A
    Settings-weights IQN run with bonuses logs an "IQN hint". Test: `python tests/test_iqn_rewards.py`.
  - `iqn_net` ("wide" default / "classic"): new IQN v1 runs get `{"arch": "mlp", "hid": 512, "head": "factored",
    "modes": M}` (iqn.json `net`; `layout_cfg` -> `_iqn_net` -> `cfg["_net"]`); the factored head now lives in
    `IQNNet` (`advantage()`), IQN2Net uses it (keys/outputs unchanged). Runs without `net` = classic 256 flat, byte-
    identical. Driving copy of a wide net uses 2 torch threads (q batch 8: 1.0 ms classic vs 2.9 ms wide at 2 threads).
    Test: `python tests/test_iqn_net.py`.
  - Learner: one update = `learn_step` (float16 obs converted on the GPU, one packed host copy, loss / mean Q summed on
    the device and read by `flush_stats` every PUBLISH_EVERY updates, `_foreach` soft update). Same math: 
    `python tests/bench_learner.py` checks 5 updates against 437df17's loop (0 difference) and prints updates/s
    (GTX 1650, hid 512: ~34 -> ~44/s). Next win: `ObsNorm.forward`'s `float(self.active)` syncs the GPU each forward.
- **caelid_13 update (2026-12-13, plan docs/plans/caelid_13_update.md):** caelid_11 (= caelid_10 + growing mini-race,
  line bursts, smoothed driver) had a 0.3-0.5 s worse no-random median; caelid_12 blew up DURING the 3M-6M growth
  (so the 710k replay was not proven guilty). New-run defaults are back to caelid_10: `iqn_minirace_end_s` 0,
  `iqn_burst` 0, `iqn_ema` 0 (settings kept; caelid_11/12 keep growth via iqn.json `mr_end`, ema/burst via their config).
  - **Linesight learner** (`iqn_learner` "linesight" for NEW IQN v1/v2 runs, iqn.json `learner`; missing = "classic"
    = bit-identical old learner, tests/test_iqn_learner.py): RAdam (eps 1e-4), decoupled weight decay x(1 - lr/50)
    per update on the online net (norm buffers excluded), target self-loss clamp ratio 4 (`self_loss_clamp`, EMAs in
    latest.pt `sl` + blow-up snapshots), LR `LR_LS` log-linear: 1e-3 -> 5e-5 at 3M, held to 12M, 1e-5 at 15M
    (`lr_at`). Why: every good caelid run flattened at 5-10M steps while our LR kept falling; Linesight (main,
    checked 2026-12-13) holds 5e-5. A saved optimizer of the other learner type is never loaded (fresh, logged).
    `iqn_lr_hold_m` (12, 3..100, all Linesight-learner runs, read at every start; classic ignores it): million steps
    the 5e-5 hold ends, then 3M steps down to 1e-5 (`ls_points`; 12 = the old schedule exactly). caelid_13 went flat
    when the LR hit 1e-5 at 15M: A/B a later floor. The learner logs the schedule at start.
  - **LR drop when flat** (`iqn_lr_auto` true; 2026-12-26; one-map runs, Linesight learner, read at start; docs/plans/one_map_update.md):
    guard.py `FlatWatch` (main process) compares the median of the no-random spawn laps (not finished = inf) of the last 1.5M steps with the
    1.5M before; -1..+0.3 % in 3 checks 0.2M apart, not before 6M -> the 5e-5 -> 1e-5 fall starts now (`lr_hold`; `iqn_lr_hold_m` = the
    latest moment). Fast laps (p10) 3 % faster within 1.5M steps after it (a trick found) -> normal schedule again. ctr[4] / [5] = step + p10 ms, saved only in
    latest.pt `lr_drop` (not in iqn.json: a warm start would copy it; from champion.pt or setting off = none). A restart reads the laps back
    from the end of events.jsonl. Laps are cleared after a network swap (rollback, blow-up; k=swap). Adaptive rewards stand still after it. Events k=lr, upd events `lr`. tests/test_flat_watch.py.
    Why: caelid_13's drop 44.90 -> 44.34 s median. Real test 2026-12-26 (caelid_from_universal at 11M steps, 40 min each, one run per
    arm, this update with averaged tests + no slide tries on pace laps against 0541a73): no-random median of the last 10 min 44.398 / 44.655,
    finished 100 / 95 %, champion 44.268 / 44.280 (record 44.047). Steadier, best laps equal; flat again after ~20 min (LR < 1.8e-5).
  - **Learning stretch** (`iqn_nstep` 3, 1..10; all IQN runs, read at every start; `iqn.set_nstep` in train() AND
    learner_proc before the replay is laid out): steps per learning sample; the replay is rebuilt each start, so it can
    change on resume. Samples still stop at the first non-greedy action. tests/test_nstep.py.
  - Removed 2026-12-24, never helped: the plateau kick (two runs got worse right after it: caelid_13 100 % -> 10 % finishing, TerraVia
    45 % -> 12 %), half-precision learning (5x slower on the GTX 1650), slide tries in the search (no gain in 40 places).
- **New IQN run from another run** (2026-12-23, Kris asked; freeze exception): `iqn_warm_run` ("Start from run", IQN v1)
  naming an IQN run (any map): `warm_from_iqn` writes that run's champion.pt (else latest.pt) as the new run's latest.pt
  at step `WARM_STEPS` 3M (LR 5e-5, end epsilon; LR 1e-3 + random driving would wipe it out) + its iqn.json (`warm` = its
  name; layout and learning rules come from there, not from Settings; search on), then the normal resume runs (fresh optimizer, 100k refill).
  Inputs that never varied on the old map (norm.var < 1e-6, e.g. surfaces it lacks) get weight 0 = neutral; norm.count
  capped at 1.6e6 so the statistics follow the new map. Blow-up guard waits until 5M. New Linesight rewards. Only for runs
  without a model; unknown run / resume off on a trained run -> refuses. Setting under Advanced; new_map.py no longer asks.
  Not proven: Sapphire_A's champion on Caelid without training got stuck after 9 m (30 m with all surface inputs off): it
  steers full lock away from the line at the start, so it learned its own map's route, not line following. Input fixes
  didn't change that. Compare a run with Caelid from zero (caelidftmicrovert: first champion 8.6 min, 47.668 at 14 min).
  Test: tests/test_start_from_run.py.
- **Learner waits removed (2026-12-25, all IQN runs; found with py-spy on Kris's PC: learner 98 % busy, GPU only 65 %):**
  - `steps_to_cpu`: after a resume torch keeps RAdam's step counters on the GPU; each update read them back per layer and waited for
    all GPU work (18 % of the learner's time). Every `opt.load_state_dict` must be followed by it.
  - `per_table` / `per_sample`: the sampling table is a running sum over blocks of 64 rows (0.5 ms, was 11 ms at 2M rows). It was redone at
    EVERY update while the memory fills, which likely was the 25-30 updates/s stretch after a start (36 when full). Same draws as before for a
    fresh table; the weights use each row's real chance; a row emptied since the table was made gets weight 0.
  - tests/test_learner_speed.py; `python tests/bench_resume_speed.py <AI folder>` (real GPU, training stopped) measures the first one.
- **IQN speed (2026-12-08, plan v2 after caelid_8: main driving process saturated at 0.66 ms network time per step,
  cars waited 3.8 ms; learner 99% busy at 38 updates/s):**
  - `iqn_act_taus` ("grid8" default / "random32"): `choose(tau_mode=...)` -> `IQNNet.q(grid=True)` = mean over the 8
    fixed midpoints of [lo, 1] (risk laps lo 0.5) instead of 32 random taus: ~3x cheaper (wide net batch 8: 6.2 ->
    2.1 ms single thread), deterministic picks; applies to driving, tests, drive, also on resume. The learner keeps
    random taus. Wide driving copy uses 2 threads only with random32. Test: `python tests/test_iqn_act.py`.
  - `ObsNorm._on` caches `active` (set by update() and `_load_from_state_dict`): no GPU sync per forward.
  - **Learner data path (caelid_13 P3, CUDA only; CPU = old code):** `sample_batch` gathers replay rows into
    page-locked buffers (`PinnedBatch`, 2 sets) and copies non_blocking; `per_defer` copies the new priorities back
    without waiting and writes them one update later (`per_flush` before save / blow-up priority reset / exit;
    `st["defer"]` False = old immediate path). Same sampling scheme (the cumsum was already up to 10 updates old).
    GTX 1650, hid 512 factored, 300k x 621 replay, PER: 38-40 -> 41-42 updates/s; the GPU math alone is ~44/s
    (matmuls at ~2 TFLOPS), so 48/s needs fewer FLOPs, not a faster data path. Test: `python tests/test_learner_speed.py`.
- **Run safety (2026-12-08, after caelid_8: the 45.066 champion's own line made EVERY saved net crash after CP3, full-lap
  finishes 93 % -> 0 % in 2 min, 50 min unnoticed; same nets finish on the PB line):**
  - **Checked target switches** (`target_check`, on, PPO + IQN testers): before a promotion rebuilds line/ghost,
    `common.target_promote_begin` -> `save_good_target` copies the proven target files to `target_good/`; after it
    `target_check.json` {champ_ms, tests, fails}. Next tests: 2 non-finishes in the first 3 -> `restore_target`
    (files back, `target_block.json` = that champion's line is never rebuilt again until a new champion; champion
    weights/time/txt and champion_actions.json stay), else "New target line proven". Event k=target what=reverted. Test tests/test_target_check.py.
  - **Champion = fastest test, target = fastest reliable test** (2026-12-24, Kris: tests below the orange line didn't move it; until
    then a faster test with too few finishes was dropped: 20 times on universal_2, always 1/3 or 2/8 with the no-random try the fast
    one). A faster test always sets champion_ms, seed, champion.txt, champion_actions.json. The target (network file, champ_trace,
    line, ghost, own line, target check, rollback margin) only moves to a lap faster than best.json `target_ms` (`common.target_ms`;
    missing = champion_ms) when `promote_min_finish` (0.5) of its tries finished (the FIRST always counts); logs "(only 1/3 tries
    finished: the target line stays)" / "-> new target line". `line_try`: line /
    ghost / champ_trace from the no-random try when it finished within 0.3 s of the best try; champion_ms,
    champion_actions, champion.txt, seed from the best try. best.json is written before the line rebuild (labels).
  - **Champion margin** (`promote_margin_ms` 0 = any gain, 0..1000; both testers, `common.promote_margin_note`): a faster test must beat the champion by MORE than this (first champion always counts); else log "(N ms faster than the champion: not promoted (margin M ms))", never a bad test for rollback. tests/test_promote_margin.py.
  - **Collapse guard** (`collapse_guard`, on; guard.py `CollapseGuard`, main process, PPO + IQN; PPO skips pool laps and
    base runs): full laps (IQN: exploitation laps when any), 5-min rolling finish rate (>= 20 laps); healthy once
    >= 60 %; then < 15 % for 5 min (25 % until 2026-12-22: two false alarms on Sapphire_A, which finishes ~20 %) -> `restore_target` + `ROLLBACK` file, at most once per hour (`collapse.json`),
    must be healthy again before the next action. Log "Collapse guard: ... rolling back ...", event k=collapse.
  - **No ghost inputs for new IQN v1 runs** (`iqn_ghost_inputs` false): the 5 ghost extras (phi/5, ghost pace here /
    +25 m / +60 m, speed - pace) are 0 (`cfg["_ghost_in"]`, iqn.json `ghost_in`; missing = on, existing runs keep them).
  - **GPU check** (gpuinfo.py, nvidia-smi, 60 s cache, never raises): warning at IQN/PPO start when other programs use
    >= 20 % of the GPU (caelid_8: Trackmania.exe ~45 %, learner 38 -> 25 updates/s); the 5-min line adds a warning
    while a Trackmania process is on the GPU. "Learner is the limit" warning (at most every 30 min) advises lower
    Reuse / closing GPU programs, never fewer cars.
  - **Fragility gauge** (view only): `choose(gaps=...)` -> 5-min line "Action gaps (best vs 2nd): median, 10 % below".
    caelid_8's champion: gaps 0.0001-0.0015 on half its steps.
- **Section fallback** (`SectionTracker`, PPO + IQN, only with a `pb_file`): per checkpoint section, outcome of
  every lap that reaches it (fail = stuck / off-zone / far off line / behind ghost / timeout), window 200. >70%
  failing (>= `MIN_N` 100 laps reaching it), only after the run's first finished FULL lap (`full_done`), and a REAL AI
  route exists (`common.section_route`: sec_best_<k> that starts at CP k and ends on
  CP k+1, or a finished lap with the PB's checkpoint count, and <= `AI_SECTION_MAX_X` (1.3) x the PB's section time;
  an 84 s "AI route" once gave a 84 s target pace) -> mode "ai"; `build_guide` applies the same rule, else the PB: `build_guide` uses the AI's
  fastest route there (line + ghost + VCPs). Back to "pb" when 3 laps drive the whole section within 15 m of the PB
  route (`secs_wr` in lap info), or a periodic "try" (after 10 min, doubling to 1 h; 50 laps, <=50% fail = keep).
  Neither happens while the AI's route is within 15 m of the PB's (`_same_road`): moving the line then only broke laps that
  got through (Sapphire_A 2026-12-21: 80 % past CP1 -> 3 %, every ~10 min). tests/test_section_same_road.py.
  Every switch is an event (k=section). Hysteresis: after a switch the target is kept >= 10 min (`HOLD_S`), to AI
  needs > 80 % fail, back to PB needs 5 laps on the PB route or a retry with <= 40 % fail; at most one log line per
  section per 10 min. `sec_fallback` setting turns it off.
- **Difficulty input** (`DIFF_COL`, right before the surface block): failure rate of the current section. PPO weights each
  sample's entropy bonus by `1 + 3 * difficulty` (`focus_entropy`, wraps `policy.evaluate_actions`): more
  exploration only where laps keep failing. Old PPO checkpoints are widened by `migrate()`.
- **PB guide:** `pb_file` (TICK input text of Kris's PB) is replayed once to trace *where/when* it drove; it becomes
  the target line + ghost; per checkpoint section the faster of PB vs AI best run is used (`build_guide`). The AI
  never drives the PB inputs (Kris was explicit about this).
- **Virtual checkpoints** every `vcp_every_s` of ghost pace: flat bonus + split vs ghost.
- **Mid-track starts** (snapshots along champion lap / PB) after the first finished lap; WITH a `pb_file` they start
  right away from the PB's states only (PPO + IQN; Shemesh: 12887 IQN laps, none past CP1, so later sections never got
  practice), the champion lap joins once it exists (PPO). IQN uses
  `iqn_mid_start_p` (0.2); since 2026-12-22 the champion lap joins the PB's start points in IQN too (Sapphire_A arrived at the last
  jump at 160 m/s but only practised it from PB starts at 223 m/s: 32 % finish), each source spread over its whole lap when it
  would not fit its half of the snapshots; built BEFORE
  `g.reset()` in `reset()` (an earlier bug made laps start at the finish).
- **Depth picture** (`depth_view`, default off, PPO only; Kris lifted the freeze for it; tickgym 1.2 `Gym.render`,
  needs TICK 3.5): every step (inside `_read_lidar`, timed as TICK) one extra round trip renders a 32 x 8 DISTANCE
  image (`DEPTH_*` in env.py: 140 degrees wide, 150 m, camera 1.2 m above the car looking a little down via
  `look_rotation`, car frame). Pixel = 1 - log1p(d) / log1p(150) (1 = close, 0 = nothing). The 256 inputs
  (`N_DEPTH`) END the non-lidar block: the instance `env.N_BASE` = TMEnv.N_BASE (564) + 256, levels.json `obs_base`
  820. `migrate()` converts both ways: `widen_columns` (also narrows: turning it off drops the depth columns) now
  also remaps `obs_norm.mean/var` (new inputs mean 0 / var 1; before, ANY layout conversion lost the input stats).
  Proof: converted 611 -> 867 -> 611, identical deterministic actions on 60 states with random depth values and
  active ObsNorm. SIL (`sil.npz`) restarts its collection on a layout change. A refused render (GymError) = empty
  picture, logged once; connection errors end the lap. `fit_depth(cfg, model)`: drive / transfer use the model's
  own layout whatever Settings say; hub verify forces it off; packs refuse to export depth runs; IQN ignores it
  ("The depth picture is PPO-only"). Old tickgym: train stops with "needs tickgym 1.2 and TICK 3.5" (`depth_ok`).
  `check` adds a "depth picture" line whenever tickgym can render; `bench` compares depth on/off at the best car
  count (bench.json `depth_other`, dashboard benchmark text). Fake: `G.render` (flat road + `TICKGYM_FAKE_WALL`
  wall); `TICKGYM_FAKE_OLD=1` hides render (tickgym 1.1).
- **Start shake** (`mid_jitter_s` 0.5, `mid_jitter_steer` 25; training only, PPO + IQN): every mid-track start used to
  restore the exact same snapshot. After `g.restore` (`TMEnv._shake`) the car drives 0..mid_jitter_s of shake steps:
  the snapshot's last action (`st["pa"]`) + steer noise N(0, mid_jitter_steer), 15 % random throttle mode (gas-biased),
  `self.np_random`; no reward/stats, last-action inputs + speed/checkpoints from the final state. Finish / checkpoint
  taken / slowed below 1.5 m/s (from a faster start point) during the shake -> re-restore, no shake. Snapshot spacing
  gets a random offset [0, mid_every) per rebuild (`_build_starts`, `_starts_from_record`). Lap events `shake` (steps).
  Until 2026-12-23 start points from the PB had no last action (`pa` zeros), so the shake drove them straight on full gas: a start inside
  a ghost's drift or braking zone was straightened out before the AI got the car. Now `pa` = the PB's last two inputs (part of the
  car's state, never learned from). tests/test_starts_pb.py.
  mid_jitter_s 0 = old behaviour exactly (seeded resets byte-identical). Tests / Play champion never shake.
- **Branch save / restore (search, car side; plan docs/plans/search_update.md A):** `TMEnv.branch_save()` discards the
  previous branch snapshot, takes `g.snapshot()` and deep-copies `env.BRANCH_STATE` (every per-lap attribute step()
  changes; `BRANCH_IGNORE` = stats / gym / what only reset and the loaders set); `branch_restore()` puts both back
  (any number of times) and returns the obs at the branch; reset() / close() discard it (mid-start limit stays max-2,
  so 62 + 1 fits). `env.trial` (car_worker) skips `_blame` / `_track_loss`; a lap with a branch (`env.branched`)
  skips best_run / best_trace / sec_best. car_worker messages: `{"spawn"}` = no-reply control as before;
  `{"branch": True}` (trial on) / `{"restore": True}` reply `("step", obs, 0.0, False, {"restored": True}, tm)`, not
  counted as steps in CarPool.prof; `{"commit": a}` = trial off, step a; a lap end in trial mode sets
  terminal_observation / TimeLimit.truncated but does not reset. `CarPool.send` passes dicts through. Fake: snapshots
  hold the full car state, `discard` drops them, 64 per gym (`SnapshotLimitError`). tests/test_branch.py (static +
  dynamic attribute guard, identity across a checkpoint / lap end, car_worker message table).
- **IQN search while training (2026-12-17, Kris chose it: feature-freeze exception; plan docs/plans/search_update.md
  C; search.py `Search`):** `iqn_search_cars` (2, 0..envs-1, 0 = off) + `iqn_search_tries` (8, 2..16) +
  `iqn_search_s` (1.5, 1..5: seconds each try looks ahead; read at every start), IQN v1 only.
  NEW IQN v1 runs get iqn.json `search: true` (`layout_cfg` -> `_iqn_search` = min(cars, envs - 1)); runs without it
  never search (loop byte-identical). The last N cars: drive argmax 0.5 s, `{"branch"}`, K tries of `iqn_search_s` (greedy,
  kept = last winner, steering offsets), `{"restore"}` after each, commit the winner's first 0.5 s. One batched q
  forward per poll for search rows (`search_step`); try rows -> `tpend[i]`, flushed per try (lap end -> end code, else
  0 bootstrapping); real windows flushed at each branch; dedupe of first (obs, action) over the last 2 branches
  (5 at 3 s: lookahead / 0.5 s - 1);
  branch/restore replies not counted in steps. These cars send their action values too (npq.py), else the main process
  works them out (`Search.needs_q` skips the ~14 % of replies whose action is fixed already). Search cars: no greedy / risk laps / spawn control, laps logged with
  `search: 1` but skipped by guard / tracker / stuckw / ramp; PPO warm start = normal driving. 5-min line "search: B
  branches, winners greedy / kept / offset %, +gap over greedy; search laps N". Search cars drive ~25x fewer real
  laps (expected; 1 + tries x lookahead / 0.5 s). Champion tests / Play unchanged. Test: `python tests/test_search_train.py [--corner]`.
- **Champion tests only after the first finished FULL lap** of the run: `common.full_lap_done` = a champion exists or
  events.jsonl has a finished lap with mid 0 (not pool); best_run.json alone no longer counts (caelid_v2: tests from
  17:53 with 0 full finishes). PPO `finished_once`, IQN `C["full"]`, dashboard `tests_can_run` use the same rule;
  base: per map, the tester skips pool maps never finished. Dashboard: "... after the first finished full lap".
- **Lap limit vs lap time:** a champion test ending "timeout" never counts as a bad test (no rollback), logged once per
  tester process. `rewards.lap_limit_warning` (training start, PPO + IQN) and the dashboard banner (`_lap_limit_warn`,
  computed without torch) warn when max_lap_seconds < 1.3 x max(champion, PB). `_reward_warnings` at start:
  w_finish 0, or break-even speed (20 x w_time / w_progress) > 20 m/s.
- **Hung IQN tester:** a champion test running longer than PPO's limit (see Freezes) restarts the tester. `write_json`
  retries 3x (Windows file locks), then says so once per file.
- **hang.txt:** idle testers (PPO + IQN, waiting on their queue) call `watchdog_off()` first: no false hang dumps.
- **Wall-hit penalty** (`_hit_penalty`): w_hit x min(1, speed lost / 10 m/s) x ramp factor. `HitRamp` (setting
  `w_hit_ramp`, default on): finish rate of the last 100 full laps < 30 % -> 25 %, linear to 100 % at 60 %; once 60 %
  is reached (>= 20 laps) it stays 100 % (`reached`). Per run folder (per map in base runs); event k=hit_ramp on
  changes; shown in the reward breakdown card.
- **Champion tests:** best of `test_tries` (argmax + seeded sampling, reproducible), `test_tries_close` (8) once the
  champion is within `test_close_s` (0.5 s) of the PB (`pb_seconds`, else the traced PB file's time; `test_tries()`);
  the test event logs tries + winning seed, Play champion replays `champion_seed`. **Ghost follows the champion
  only** (`champion_ghost`, called by both testers when the champion improves or no ghost exists; PB-guide runs
  rebuild the guide there): training laps only update best_run.txt/best_trace (no ghost/guide rebuild). Event
  k=target {what: ghost, ms, ghost_ms}. PPO uses EMA weights and
  `target_kl=0.02`; rollback after `rollback_after` bad tests (IQN only if `iqn_rollback`, default off). Both algos test in a spawn process (busy flag,
  restarted if it dies); the tester writes `ROLLBACK`, the learner loads the champion and deletes the flag.
- **PPO is the main algorithm** (Kris, after IQN stalled on Training - 22). IQN code + settings stay; the dashboard
  shows IQN settings only when IQN is chosen. Defaults = recommended PPO setup: minimal rewards, 8 cars, 50 ms,
  mid-starts 0.25 (after the first finish), best-of-3 tests.
- **Kris rejected:** input bruteforce / TAS polishing ("pure AI learning is best");  random switching of steering layouts mid-training.

- **Recall inputs (2026-12-09, Kris asked for "memory"; plan docs/plans/memory_update.md):** setting `recall`
  (default OFF until an A/B shows it helps), NEW runs only, PPO + IQN v1 (iqn2 never). `N_RECALL` 16 inputs = what the
  car did 2.0 / 1.5 / 1.0 / 0.5 s ago (sideways speed /30, yaw rate /5, steer sent /127, speed /100; `_rdq` deque, one
  sample per car step, lag = 0.5 s / step length), after the surface block and BEFORE the depth picture (depth stays
  last, so its widen_columns toggling still works). Fixed per run: PPO levels.json `recall` (`run_recall`: a run with a
  model and resume on keeps it, missing = off), IQN iqn.json `recall` (`layout_cfg`); `cfg["_recall"]` reaches cars,
  testers and play. Lap start = the spawn sample repeated; start points store their last 2 s (`st["recall"]`, from
  `_build_starts` / `_starts_from_record`), the start shake pushes its own steps. `fit_layout(cfg, model)` (alias
  `fit_depth`) sets depth_view + _recall from a model's input count. Packs refuse recall runs. Not an LSTM on purpose
  (sequence replay / rollouts / hidden state everywhere = ~10x code); upgrade only if recall wins and 2 s is the limit.
  Measure: `python tm_ai.py ab --maps <map>|<pb> --minutes 60 --set recall=true`. Tests: tests/test_recall.py,
  test_recall_layout.py, test_recall_gate.py (fake gate `TICKGYM_FAKE_RECALL`).
- **Grip inputs (2026-12-18, tickgym 1.3 / TICK 3.6 runtime fields; Kris asked to use the new tickgym):** setting
  `grip_inputs` (default ON), NEW runs only, PPO + IQN v1 (iqn2 never), fixed per run like surf_more (PPO levels.json
  `grip_inputs` via `run_recall`, IQN iqn.json `grip`; missing = off, so every run from before resumes unchanged: fake
  resume test + TerraVia's layout 859 + time-left = iqn.json n_in 860). `N_GRIP` 4 inputs after page 2, before depth
  (`grip_on`, `cfg["_grip"]`, `TMEnv._grip_block`): `slip_excess_ratio` (clip 0..5), `soft_surface_peak_wheel_count`/4,
  brake malus start / end tick ages as 1 (now) .. 0 (>= 2 s ago; TICK reads 5000 when there was none). Zero with
  extra_obs off. TerraVia sample (6 random laps): slip_excess non-zero on 0.7 % of steps (max 2.5), soft peak and brake
  malus never fired on asphalt. `fit_layout` knows all 16 combos. Packs refuse grip runs. A/B:
  `python tm_ai.py ab --maps <map>|<pb> --minutes 60 --set grip_inputs=false`.
- **Second material page (2026-12-16, new_map_plan P4, Kris-approved):** Kris's 16 material slots were full, so new
  maps' surfaces (Saphire: ids 3, 12, 62) all read "other". Setting `surf_more` (default ON), NEW runs only, PPO + IQN
  v1 (iqn2 never): `N_SURF2` 238 inputs = material one-hot per wheel + the same `SURF_RAYS` (`TMEnv._materials(t,
  "material2")`) over 16 more slots (`_materials.json` "material2", slot 16 = beyond 32; ids with a first-page slot
  are all-zero rows there). The first page reads exactly as before (those ids still set its "other"). Placed after
  recall, before depth (`surf2_on`, `cfg["_surf2"]`). Fixed per run like recall: PPO levels.json `surf_more`
  (`run_recall(cfg, rd, "surf_more", True)`), IQN iqn.json `surf_more` (`layout_cfg`); missing = off, so every run
  from before resumes byte-identically (fake: old vs new code drive the old model with the same 275 actions).
  `fit_layout` knows all 8 recall / page 2 / depth combos; depth toggling on a page-2 run still converts (prefix copy).
  Packs refuse page-2 runs (pack format unchanged: no new fingerprint / CODE_VERSION); turn it off before training a
  run meant for export. Test: tests/test_surf_more.py.
- **IQN champion tries (2026-12-09, after caelid_9):** the IQN tester now uses `test_tries()` like PPO (best of
  `test_tries_close` once the champion is within `test_close_s` of the PB; before, IQN always used `test_tries`). The
  5-min exploitation line adds the median lap time. caelid_9 review: exploitation-lap median 45.11 s, 10th percentile
  44.88; the 44.61 best lap was 1 of ~1150 laps; champion tests matched that median. A new champion is rare draws,
  so more tests (lower `test_every_laps`) and more tries find it sooner. Judge runs by the exploitation median, not
  the champion alone.
- **Every second champion test drives an average** (2026-12-26, one-map IQN v1 runs with `iqn_ema` 0, no setting; `iqn.AvgNet`): parameters
  averaged over ~50 weight copies (~25 s), input statistics from the newest network; champion.pt is then that average. Test events `avg: 1`, log
  "calmer network". Starts again when the learner swaps networks (`ctr[6]`: ROLLBACK, blow-up guard); raw tests until it has 50 copies. Cars,
  latest.pt and no-random laps stay raw. Why: averaged weights drove the same mean lap with half the jitter on the 2D test track. Caelid
  2026-12-26, 36 tests each: median 44.386 averaged, 44.443 raw; 7 of 9 champions came from averaged tests. tests/test_avg_tests.py.
- **Merge of main (2026-12-09):** start shake + depth picture are in this branch; depth_on ignores iqn2 and the start
  shake is off for iqn2 (the frontier start prefix would miss the shake steps). IQN v1 runs (caelid_8) get the shake on
  their mid-track starts after the resume.

## IQN v2 (`algo: "iqn2"`, new runs only; plan: docs/plans/iqn_v2.md)
Catch-up with real-game AIs (Linesight-style) on skill maps. `iqn` and PPO are untouched; iqn2 reuses CarPool,
SharedReplay, learner/tester processes, mini-races, PER and the schedules of iqn.py (`env.iqn` is True for both,
`env.iqn2` only for v2).
- **Depth camera:** `cam_w` x `cam_h` (32 x 8) ray grid, yaw +-`cam_fov`/2 (120), pitch +15..-35, 150 m
  (`env.cam_dirs`), appended to the lidar (one scan). Obs = [floats `n_float` = N_BASE + 41 lidar][camera
  distance/150][camera surface = (vocab slot + 1)/17, 0 = no hit].
- **IQN2Net** (iqn.py): CNN 16-32-64 (stride 1/2/2) on the 2-channel image + normalised floats (+ time left) ->
  512 MLP -> dueling IQN heads. `make_net(spec)`; spec `cfg["_net"]` = {arch, cam, n_float}, saved in iqn.json
  `net` (drive uses it). Only the float inputs are normalised (`norm_part`). Default replay 500k (if iqn_buffer is
  at its default).
- **Actions:** `iqn2_actions` "keys12" = steer [-127, 0, 127] x gas/coast/brake/gas+brake (`steer_levels(3)`);
  "analog" = 21 x 4.
- **Shared action head** (`iqn2_head` "factored", NEW IQN v2 runs; iqn.json `net.head`, older runs = "flat" and keep
  it): A(k) = A_steer(k // modes) + A_mode(k % modes) + A_joint(k) on the shared advantage hidden layer, A_joint's last
  layer zero-initialised (starts as a pure steering + throttle sum), then the usual dueling mean-subtraction. Every
  step teaches its steering level and throttle mode instead of 1 of 84 combinations (caelid_5, flat 84 actions: no
  finishes in 50 min). Fake 84-action runs: same lap times as flat (fake too easy to separate); old-run resume = flat.
- **Fixed rules:** `iqn2_rules` (no section fallback, no own line, no behind-ghost cuts); `freeze_iqn2_rewards`
  writes rewards.json preset "iqn2" (minimal weights, ghost 0, wall hit 0, legacy 0) for a new run; backward
  progress is paid in full (`TMEnv._paid_dp`, iqn: capped at -10 m).
- **Frontier:** a training lap that gets further than `frontier_actions.json` (s, acts incl. the start point's
  prefix, ticks) replaces it. Start points (`frontier_p` 0.5 of laps) come from champion_actions.json, else the
  frontier drive, also before any finish; spacing widens to fit the snapshot limit; a start point's lap gets the
  full max_lap_seconds from there. No PB file and < 2 checkpoints: the line = the frontier drive, continued
  straight through the route points ahead (centerline.json `frontier: true`, rebuilt every +20 m; the first
  finished champion test replaces it).
- **Not done (rulings):** recovery starts after falls, random shake of start states (no shake code exists yet).
- **Speed line:** laps/hour added to the 5-min profiling line (iqn + iqn2; `laps_h` in prof events).
- **A/B:** `python tm_ai.py ab --maps a[,b|pb.txt] --minutes 120`: fresh `ab_iqn_<i>` / `ab_iqn2_<i>` runs per
  map via `run_trial`; best time + furthest full-start progress at 1/4, 1/2, 1 of the time ->
  `runs/_ab/ab_<time>.json` + table. `--set key=value [--seeds 2]` (`ab_set`): A/B of ONE setting with the same algo,
  arms `ab_base_<i>_s<k>` / `ab_set_<i>_s<k>` (no seed setting: each run is its own sample), mean + per seed.
- Tests: `python tests/test_iqn2.py` (unit + 1-min fake training + A/B end to end, ~5 min; also the caelid_3 fixes:
  no-progress end, timeout not terminal, gamma cap, secret redaction, section start focus).
- **Secrets:** the start event in events.jsonl stores `common.redact(cfg)`: settings named *webhook* / *token* / *key* /
  *secret* -> "***" (runs started before this still hold them in plain text).

## Speed
- Profiling every 5 min (`TMAI_PROF_S`): per car step TICK / inputs / rewards / waiting-for-action ms, learner
  updates/s, busy %, achieved reuse, tester seconds per test; dashboard card "Where the time goes".
- All telemetry groups requested are used by inputs (SHAPE is not requested). `lidar_every` > 1 opens the gym
  without lidar and calls `g.raycast()` every N steps (an extra round trip, so it only pays if the step's own
  scan is expensive: measure with bench, which compares both).
- PPO uses `make_pool_vecenv` (lock-step VecEnv on `CarPool`, PPO's rollouts need lock-step) instead of SubprocVecEnv.

## Checkpoints + play
- `atomic_save()`: tmp + rename, previous file kept as `<name>.prev.<ext>` (PPO latest.zip, IQN latest.pt +
  champion.pt). IQN resume: latest.pt, else latest.prev.pt (broken latest.pt -> latest.corrupt.pt), the real
  exception is logged; both broken -> the learner stops with a clear message (never starts fresh silently).
- Play champion (PPO + IQN, `replay_champion`): replays `champion_actions.json` (the test's own lap, now with
  `ticks`) -> play.txt; warns if play differs from champion_ms by > 0.01 s. Re-driving the network did not reproduce
  the time (27.7 vs 20.6 s): its inputs (ghost, line, section rates) changed since the test and IQN samples its
  quantiles with unseeded torch.rand (tests + network fallback now `torch.manual_seed`). Network drive only when no
  recording exists (or `--model`).
- IQN `drive` with no champion yet (no champion_actions.json, no champion.pt): one greedy lap (eps 0) of latest.pt
  (`ema` if saved, else `net`) -> `latest_play.txt` even when it does not finish, one line "ended '<why>' after
  checkpoint N at x/z, race s"; no play.txt / play_result.json. Test: `python tests/test_drive_latest.py`.
- IQN device: `pick_device` test-allocates on the GPU; unavailable/busy/OOM -> CPU with one message (main process
  decides, learner gets `_iqn_dev`; falls back again if moving the net to the GPU fails).
- Log hygiene: mid-start build logged once per rebuild (`starts_logged.json`, cleared at train start); shared
  replay unlinked exactly once and child processes no longer unregister it (Python 3.12 resource_tracker KeyError);
  SB3 schedule deprecation warnings filtered, PPO lr decay uses `ppo_ext.ConstLR`.

## Freezes
- **TICK / tickgym versions (2026-12-18: tickgym 1.3.0 = TICK 3.6, back to normal):** the 2026-12-17 Trackmania update
  broke TICK 3.5 (every map "map-invalid"); tickgym 1.3.0 speaks TICK 3.6, same API for everything tm_ai uses (telemetry
  read by name, `step(steer=int)`, snapshots, render). The TICK 3.5 workaround (start_tick35.bat, `data-tick35` folder)
  is gone (the folder is left on disk). `common.ensure_tick_services` (PPO + IQN train start, dashboard start,
  `start_tick.bat`; Windows only): when 46321/46323 are closed and `current-version` is the TICK tickgym speaks
  (`tickgym_needs`), it starts that version's TickDataService + TickOptimizer (own consoles, fresh random key) on TICK's
  normal data folder `TickTASTool\data`, then copies the game folders from the data service to the optimizer (GET/PUT
  /api/game/resources with X-Tick-Data-Service-Key / X-Tick-Optimizer-Key), else maps fail "game-resources-missing".
  Mismatch -> one line telling to pip install -U tickgym; `tick_version_hint` on car start errors. Close those two
  consoles before TICK Manager's Start Services (same ports). Test: tests/test_tick_services.py.
  Not used on purpose: float steers (`Action.float_steer`; the game's replays keep steers only as -127..127 steps),
  `Gym.optimize` (bruteforce). Checked 2026-12-18 on TICK 3.6.1: `check` passes game/lidar/surfaces/depth/determinism;
  Play champion matches exactly on BetterTrain14 (8.413), BetterTrain14_2 (7.903), caelid_13 (44.178): the TM update did
  not change those maps' physics. TerraVia's champion_actions.json is a 42.228 lap vs best.json 42.194 (old mismatch in
  that run, not the update).
- tickgym calls time out (gym 20 s, HTTP 60 s); timeouts end the lap like a `TransportError`.
- **Out of memory (Windows error 1455, paging file too small; also MemoryError):** cars and the IQN learner are started
  through `boot.py` (imports torch/tickgym inside a try, so an import that dies on 1455 is reported as text);
  `tm_ai.py` skips its imports when re-imported as `__mp_main__`. `is_low_memory` on a car / learner error ->
  `LowMemory` -> status "out of memory ...", one message (`LOW_MEM_MSG`: raise Windows virtual memory or use fewer
  cars), exit code 4, no retries. Fake: `TICKGYM_FAKE_FAIL` file containing `1455`.
- **Cars default:** `envs` = min(8, CPU threads - 4) (8 on a 12-thread Ryzen 5 5600). IQN warns in the 5-min profile
  when the achieved reuse < 80 % of `iqn_reuse` (learner can't keep up) and suggests a car count.
- `CarPool`: a car whose process fails (e.g. `TransportError: timed out`, EOF) is replaced like a hung one, its
  lap ends "car restarted"; replacement start-ups are retried; the same car failing 3 times in 5 min stops the run.
- `CarPool`: a car not answering within max(120 s, 3 x max_lap_seconds) (`TMAI_CAR_DEADLINE`) is killed and replaced;
  its lap ends "car restarted". Car start-up waits feed the watchdog.
- PPO: freeze guard max(180 s, 2 x max_lap_seconds + 60); a champion test running longer than
  max tries x (1.3 x max_lap_seconds + 20) + 180 s restarts the tester.
- `watchdog()` re-arms faulthandler (stacks -> `hang.txt`, kept open). `freeze_guard()` thread in the trainer: 180 s
  without `watchdog()` -> dump all threads, status.json "froze", kill children, exit 3. The dashboard restarts runs
  marked "froze" or with a stale heartbeat (pid from status.json), also runs it didn't start; max 5 per hour.

## Review 2026-12-24 (two advisors + the real run), fixed
- `prepare_guide` keeps the run's own / reverted / guide line over a restart when record + line are the same files (before, every
  Start put the record's line back while own_line.json still said "own"); a new record file resets own line + target check.
- Practice starts: IQN keeps the PB's start points on its own line (pace practice had none there); start points > 15 m off the current
  line are never picked (`st["on"]`: paid nothing, "no progress" after 4 s); `_blame` no longer assumes the list is sorted by place
  (champion's points come first, then the PB's), so crashes count for the right start point.
- Target check only for a map whose last 5 tests finished >= 4 times (best.json `recent`): Blue finishes 35 % of its tests, all 3 of its
  new lines were "reverted" for nothing.
- Search: the winner's driven steps always go into the replay with full 3-step returns (dedupe is for try rows only).
- Dashboard: Stop has no kill timer for a training it didn't start (it hit the NEXT training); a training that ended "crashed: ..." is
  restarted like a frozen one (same 5 per hour); "next champion test in" counts laps since the last test over restarts; keeps only the
  last 2000 finished laps in memory.
- Speed: watchdog re-arms once per second, `_cross` instead of np.cross, `_branch_copy`: Python per car step 3.2 -> 1.4 ms (sandbox).
- **Only the needed outputs of the network** (`IQNNet.prefer` for picks, `IQNNet.taken` for the learner; same numbers up to float
  rounding): the value of a state doesn't change which action is best, and the learner needs one action of 164. Picks 2.1 -> 1.0 ms
  (the main process was 86 % busy, mostly with this), learner ~20 % fewer FLOPs (updates/s on the GTX 1650 not measured yet).
- **Each car works out its own steering values** (npq.py, IQN v1 with grid8; no setting): the main process (one thread) was the limit, half
  of it picking. It copies the published weights into shared memory (`npq.Weights`), each car uses the newest
  ones and sends `info["q"]` (values of its new observation) with every step. `choose(q=)` keeps every decision
  in the main process. The end value of a search try, risk laps, a car's first step, warm start from PPO, iqn2, random32, growing mini-race: values from the
  main process as before. More driving per second at the same updates/s showed no clear gain on the 2D test tracks (the GPU is the limit).
  All cars read ONE shared copy of the weights (two blocks, the version says which is new): with a copy each, 4 car processes at once
  needed 0.88 ms per pick, shared 0.67 (sandbox). Kris's PC, 7 cars: before 1,139 steps/s + 37.4
  updates/s; own copies 1,300-1,500 + 28-35 (the learner lost out; priorities / own cores for it didn't help); shared copy 1,767 + 37.2.
  A change to `IQNNet.prefer` / `ObsNorm` / canon must be made in npq.py too; tests/test_npq.py compares them.
- Tests: tests/test_review_fixes2.py; **all tests: `python tests/run_all.py [name part ...]`** (each file in its own process, ~20 min).

## Testing (no game needed)
```
mkdir /tmp/t && cp *.py /tmp/t && cd /tmp/t                 # all modules (tm_ai.py is split into several)
echo '{"map":"x","run":"t","envs":2,"test_every_laps":3,"time_limit_min":1}' > config.json
PYTHONPATH=<repo>/tests python3 -u tm_ai.py train          # PPO; add "algo":"iqn" for IQN
TMAI_IQN_WARMUP=3000 ...                                   # shorter IQN warm-up for tests
```
The fake car drives straight along z for 1000 m (2 checkpoints); finishing ~13.3 s at 30 ms is optimal.
Fake map names `fake:<length>:<surface>` (asphalt 80 m/s / dirt 50 / grass 45, own material ids) for base tests.
`TICKGYM_FAKE_MS=5` makes each fake step take ~5 ms (random, like a busy TICK) for speed tests;
`TMAI_BENCH_S` / `TMAI_BENCH_CARS` shorten the benchmark. `TICKGYM_FAKE_DETOUR=1` adds a 620 m side loop at z=200 (just doable inside the 8 s far-off limit at full gas; it drifts 60 m along z so "no progress" doesn't end it);
`TICKGYM_FAKE_HICCUP=<file>`: the next step loses the connection once; `TICKGYM_FAKE_BAD=<map>`: TICK refuses that map.
`TICKGYM_FAKE_DETOUR=<file>` only while that file exists. Section fallback test: trace `pb.txt` ("0 accel 1") with
`prepare_guide` WITHOUT the detour (straight "WR" line), then train with the detour, then delete the file.
`TICKGYM_FAKE_SESS=<file>`: logs every map opened / closed and keeps sessions reusable across processes (count the openings).
`TICKGYM_FAKE_CORNER=1`: z 400..460 caps speed at 35 m/s unless gas AND brake are held (60). The fake brake now
slows the car when held without gas (random IQN driving rarely finishes in 1 min there; with the old fake it does).
Diagnose test: `TMAI_DIAG_S=25 python tm_ai.py diagnose` (~2.5 min for 4 trials). `TICKGYM_FAKE_FAIL=<file>`: resets raise TransportError while the file exists (content = how many in a row; 2 kills
a car, 100 = keeps failing -> run stops after 3). `TICKGYM_FAKE_WALL=150`: a wall at z=150 wrecks the car (speed 0 for the rest of the lap) unless it is <= 20 m/s there
(hard spot after the start); a PB that brakes for it: "0 accel 1 / 2500 accel 0 / 2500 brake 1 / 3500 brake 0 /
3500 accel 1" (fake input files are in ms) = 14.85 s. `TICKGYM_FAKE_HANG=<file>`: the next car to step after the file appears hangs forever (car replacement test).
Fake surfaces: material 16 (asphalt), dirt (6) for z 600..800, gameplay id 3 for z 300..320, ice 0; the down rays
hit and see the material 20 m ahead. `pb_seconds` 13.8 triggers best-of-8 (fake champion 13.75 s).
`time_limit_min` is an int setting (0.7 -> 0 = no limit). Always also:
`python -m py_compile *.py` and extract the `<script>` from dashboard.html and `node --check` it.
Test checkpoint conversion by training with the previous git version first, then resuming with the new one.
Refactor proof (used for the module split): train a run with every reward term on (PB guide + TICKGYM_FAKE_CORNER),
then on copies of that run drive fixed-seed scripted laps + the champion model with old and new code and compare the
per-step rewards, reward terms and lap times byte for byte. `python3 -m pyflakes` can't see through the star imports:
check that every global a function uses exists in its module (dis LOAD_GLOBAL vs module dict).
Packs + hub: `python tests/test_hub.py` (temp copy; safety checks, PR validator, index builder, file:// import,
verify incl. a faked time, benchmark). The fake game records real inputs (`export()` / `InputText`) and has map UIDs.
`TICKGYM_FAKE_RECALL=1` (memory gate, `python tests/test_recall_gate.py`): each lap is flagged 50/50 from a hash of the reset seed
(seed 0 = TMEnv's resets: hash of the gym's reset count; saved in snapshots); flagged laps show a sideways 3 m/s / yaw 0.5 rad/s kick at z 250..260 only (position unchanged).
Zone z 200..330 on all laps: gas, no brake, |steer| < 20, else crash (speed 0). Wall at z 380: flagged laps must be <= 30 m/s
there (50 m braking room; braking from 80 m/s needs ~45 m), else crash. Off = old fake.

## Conventions
- Never break running users: config changes go through `coerce`/migration; resume must keep working or move old
  files aside (never load weights under a wrong layout).
- File writes that other processes read are atomic (`write_json`, `save_npy` -> tmp + `os.replace`).
- Errors from TICK (`TransportError`) reconnect and end the lap; file trouble must never stop training.
- Dashboard: no external JS libs, dark theme, labels in plain language with defaults shown.
- Settings page is driven by ONE table in dashboard.html: `F` (key -> [short label, help, type, {min,max,step,opts,
  more,live,wide,group,iqn}]) and `SECTIONS` (order of sections + their keys). A new config key needs an entry in
  both (weights: type 'w', help comes from config.WEIGHTS). Help = "?" tooltip (with default + live/at start);
  `more` = under "More"; `live` = picked up by running cars (weights, ghost window, cut-behind). Search, changed-
  from-default dots, Reset section, validation, the sticky Save/Discard bar and the leave-with-unsaved banner all
  read that table. /api/state sends `defaults`. Dashboard cards collapse (localStorage `tmai.closed`).
  Check: every DEFAULTS key once in F and in one section; Save round trip (see the test notes in git history).
- Commit messages end with the Co-Authored-By line; the GitHub repo is public (Kristiano55/tm_ai).

## Open ideas / backlog
- Wheel contact material input (check tickgym telemetry fields via selftest).
- Learning-rate warm restart when layout/timing changes (PPO).
- Run comparison view in the dashboard.
- Check selftest's raw ice values on a real ice/snow map.
- After the freeze (Kris: "not yet"): local IQN knowledge library `brain/` (brain add <run> / brain train, curated
  memories of the AI's own driving, physics.json per surface, `start_from_brain` for new IQN runs, dashboard card).
