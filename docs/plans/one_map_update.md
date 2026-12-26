# One-map update (26 Dec 2026), plan v2 after two review rounds
Goal: faster no-random laps and champion in a one-map IQN run (40 min - 5 h). Old runs resume; base (many maps) runs unchanged.

Evidence: caelid_13's LR drop 5e-5 -> 1e-5 (12-15M steps) = median 44.90 -> 44.34, p90-p10 1.56 -> 0.25 s, p10 0.25 s faster. With
iqn_lr_hold_m 60 that never comes. 2D test track (5 seeds): a drop while the run still improves costs ~4 %, in a flat run it gains ~1 %.
Averaged weights in tests: same mean lap, half the jitter. caelid_from_universal: 44.95 at 40 min, 44.75 at 80 min, 37 % same action
between two saves a minute apart.

A. LR drops by itself once the run is flat
- `guard.py` `FlatWatch` (main process): no-random laps from the spawn (`g and not info.get("mid")`) as (ctr[0], ms or inf). Every 0.2M steps:
  median of the last W = 1.5M steps against the W before; both need >= 60 laps, start at >= 3M steps and be finite; flat = -1 % < gain < +0.3 %,
  3 checks in a row -> drop. After W more steps: median >= 3 % faster than at the drop (it found a trick) -> cancel, start fresh.
  Cleared when the collapse guard acts. Only one-map runs with the "linesight" learner and steps < iqn_lr_hold_m.
- Seeded at start from the end of events.jsonl (greedy laps, steps from the last `upd` event; broken lines skipped; cleared when steps go
  backwards; steps > ctr[0] ignored), so Stop / Start costs nothing.
- `ctr` grows to 7: [4] step of the drop (0 = none), [5] median ms at the drop (written first). Learner: `st["lr_hold"] = min(hold, ctr[4]/1e6)
  if ctr[4] else hold`; ls_points / lr_at / learn_step unchanged (3M steps from 5e-5 to 1e-5). Saved in latest.pt only (`lr_drop` [step, ms]),
  restored before ready_evt. NOT in iqn.json (a warm start copies it).
- Setting `iqn_lr_auto` (true). `lr` in upd events. Adaptive rewards stop moving once the drop has begun.
B. Every second champion test drives an averaged network (one-map runs)
- main process: `avg` = lerp 0.02 per refresh_act (~27 s); parameters only, buffers (norm.*, ipi) from the newest. Reset when the learner swaps
  networks (ROLLBACK, blow-up guard): ctr[6] += 1 in the learner under wlock. Odd tests raw, even tests averaged, `avg: 1` in the test event + log line.
  champion.pt is then the averaged network. Cars, latest.pt and A's laps keep the raw network.
C. Pace practice laps get no slide try (0 of 118 passed with one, 22 % without); wall curricula keep them. Dashboard: the "Start a new run
  from scratch" question says from which AI it starts when `iqn_warm_run` is set.
Thrown out: p10 sections for adaptive rewards (hardly changes anything, can jump), advantage learning (test track: best laps only, no mean gain),
lower epsilon, n-step 5, EMA for the cars, bigger net, kicks.
Code review: laps are cleared after every network swap (`k=swap`); laps from beyond an earlier iqn_lr_hold_m are not seeded; the way back needs
3 % within 1.5M steps, judged by the fast laps (p10), not by the usual lap (finishing more often moves that).
Real test 2026-12-26, two copies of caelid_from_universal (11M steps), 40 min each, no-random laps of the last 10 minutes:
new 44.398 s median, 100 % finished, p90 44.486, champion 44.268; before (0541a73) 44.655, 95 %, 45.391, 44.280. One run per arm.
The usual lap is 0.26 s faster and steadier, the best laps are equal, flat again after ~20 min: what is left to the record is the line.
