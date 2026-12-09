# Plan: after caelid_9 (2026-12-09)

## What caelid_9 showed (stopped at 19:54, 2 h 48 min, 13M steps)
- Champion 44.785 s (PB 44.047). The champion went 44.803 -> 44.785 in its last 65 min, so it has flattened out.
- Its laps without random moves (exploitation laps) drove **44.61-44.81 s** in the same hour. 95-100 % of them
  finished. The fastest lap of the run, 44.611, is one of them.
- The champion tests drove 44.78-45.41. These tests are single argmax laps with the driving weights as they were at
  that moment.
- Its own best sectors add up to 44.12 s.
- Conclusion: the driver is good but jittery. The weights change every 0.5 s, and a test samples one random moment.
  The champion lags the AI's real level by about 0.15 s. Chasing the PB needs a steadier driver, not new inputs.

## Items (smallest first)
1. **Average weights for champion tests (`iqn_test_ema`, default on, all IQN runs):**
   - The main process keeps a running average of the driving weights. It updates them at each `refresh_act()`, so
     every ~0.5 s, with a half-life of 30 s.
   - Champion tests use that average; driving keeps the raw weights. PPO already tests with averaged (EMA) weights.
   - ObsNorm buffers are copied exactly, not averaged.
   - It applies to existing runs too: it changes nothing in driving or in the layout, only which weights a test uses.
   - Log line at start.
2. **Test right after a fast exploitation lap (`iqn_test_on_fast`, default on):**
   - When an exploitation lap from the spawn finishes faster than the champion and the tester is idle, a test
     starts at once instead of waiting for `test_every_laps`.
   - Log "Fast lap 44.61 s: testing now".
3. **Memory on for the next run:**
   - config.json gets `recall: true`, `envs: 7` and the new run name `caelid_10`. The config of caelid_9 is kept
     as `config.caelid_9.json`.
   - The next run tests memory and items 1-2 together. It can be compared against caelid_9: same map, same cars,
     same other settings.

## Not doing
- New inputs, rewards or algorithms.
- Promoting a training lap as champion: its weights changed ~90 times during the lap, so no network can repeat it.
  Its inputs are already in best_run.txt, the Best inputs card.
- More test tries: an IQN argmax lap is deterministic, so retries add nothing.

## Helpers (2, low effort; one file each)
- **H1 (iqn.py, main loop + test_worker inbox only):** item 1, plus a unit test. The averaged copy follows the
  learner's publishes. A fresh driving network gets the same values. ObsNorm buffers are copied exactly.
- **H2 (iqn.py, lap block + the test trigger):** item 2, plus a unit test of the trigger rule.
- **Me:** config DEFAULTS and the dashboard rows. Merge, tests, a fake IQN run, resume of an old IQN run, CLAUDE.md,
  vault, push to iqn2, and the user's config.json.

## After the outside review (what was actually done)
- The review corrected the diagnosis. Exploitation laps had a median of 45.11 s; only 1 % beat 44.785, and the 44.611
  was the best of about 1150 laps. Champion tests matched that median. The champion is a rare draw, not a lagging
  measurement.
- Fix: IQN tests now use `test_tries_close` (8 tries near the PB) like PPO. Before, IQN always used 3.
- Kris's config: `test_every_laps` 150 -> 40 (the tester was idle about 90 % of the time).
- The 5-min line shows the median exploitation lap. Judge caelid_10 (memory on) against caelid_9's 45.11 median /
  44.88 10th percentile.
- Dropped: averaged test weights and the test right after a fast lap. Both were unproven or redundant.
