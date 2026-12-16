# Update 2 plan: Saphire's CP1 wall (2026-12-16)

Builds on branch `claude/project-thread-w86nbj` (update 1, not yet tested by Kris). Same rules: pure RL, fixes only,
smallest change, training never touched while it runs.

## 1. What the failing lap actually does (measured)
Training was stopped at 17:17, so I drove Saphire's latest net once with the new `drive` (on a copy of the run
folder, real TICK) and logged every step:
- 0-2.4 s: the car follows your PB line from the spawn (within 12 m), full gas, up to 237 km/h.
- 2.6 s (x 1248, z 467): your PB turns left toward x 1256 / z 451. The AI keeps going straight, leaves the road
  and drops 11 m (y 1218 -> 1207) onto a lower surface.
- 2.6-7.8 s: it drives along that lower surface 45-94 m to the side of the PB line, and **progress keeps being
  paid the whole time** (55 m -> 388.7 m, rewards up to +0.17 per step, more than on the road), because off the
  line the car's position is projected onto the line, only capped at CP1 + 5 m.
- 7.8-11.6 s: progress is capped (CP1 never taken), it slows, hits something at x 862 and the lap ends "no
  progress".

So the reward pays the AI to fall off the road at the first left turn: it collects all of section 1's progress
faster than a car that turns, and CP1 is never reached by the "correct" route often enough to learn it (3 laps in
24,000). This is a reward bug, not an exploration problem.

## 2. The fix (F1) — CODE AFTER KRIS SAYS GO
- `env.py` `TMEnv.step`, after `dp = self._paid_dp(dp)` (~line 1270): when the car is still more than
  `NEAR_LINE` (15 m, horizontal) from the line after the existing "re-acquire anywhere in this section" search
  (`self.off_line`), set `dp = 0` and leave `self._s` unchanged (no forward AND no backward change: off the line the
  matched point wobbles, and charging each backward wobble would ratchet the score down). Only the payment changes:
  `s` still feeds the inputs (line preview, extras), so a resumed net sees exactly what it saw before.
- When the car comes back within 15 m further on (a real cut), the skipped stretch is paid out at <= 10 m per step
  by the existing rule, so legitimate cuts still pay, just later.
- Side effect, wanted: a car more than 15 m off the line for 4 s gains nothing, so the existing "no progress"
  rule ends the lap after 4 s (today the fall above ran 9 s).
- Setting `progress_on_line_only` (default true), read at every start, so it also applies to **resumed** runs
  (Saphire keeps everything it learned about the rest of the map). The start log says that this changes the reward
  of resumed runs. Off = the old payment exactly. PPO, IQN and IQN v2 all go through this line.
- ~5 lines + config / dashboard row + one CLAUDE.md line.
- Trade-offs (from the review), all fixed by turning the setting off:
  - A route of the AI's own that stays > 15 m from the target line for more than 4 s now ends "no progress", in
    training AND in champion tests / hub verify; section fallback can then never learn such a route. caelid's loss
    map shows the AI within ~11 m of the PB line everywhere, so caelid-type runs are unaffected.
  - Lap stat "furthest progress" (and A/B furthest-progress figures) stop counting off-line metres.
  - IQN v2 runs resumed with an old off-line `frontier_actions.json` must beat it first (not Saphire: IQN v1).

Tests (fake tickgym, never the live folder):
- Unit: a car 50 m beside the line moving forward gets 0 progress; back within 15 m 100 m further on, it is paid
  at <= 10 m per step; with the setting off, payments equal the old code step for step.
- The detour test (`TICKGYM_FAKE_DETOUR=1`, 620 m side loop): with the fix, laps in the loop earn nothing and end
  after 4 s; the documented section-fallback detour test runs with the setting off (CLAUDE.md note).
- Short PPO resume smoke + 1-min IQN run.

## 3. How to test update 1 + 2 on Saphire (Kris)
1. Commit this morning's dashboard edits, then merge the branch into the tm-ai folder.
2. Optional: `python tm_ai.py drive` -> load `runs/Saphire/latest_play.txt` in TICK to see the fall yourself.
3. Resume Saphire (fix on by default). Judge after 20-30 min:
   - laps from the start line passing CP1 (dashboard sections table: "Fail rate" of section 1 falling below 98 %,
     or the new red hint stops appearing),
   - the first champion test (needs one finished full lap).
4. If still stuck after 30 min: fresh run `Saphire_2` (also gets the 16 extra surface slots) and look at a new
   `latest_play.txt`.

## 4. Not in this update
- Ending IQN laps sooner when the car falls (the 4 s "no progress" end is enough with F1).
- `mid-start` / exploration tuning (`iqn_mid_start_p`, `iqn_burst`): only if F1 doesn't free CP1.
- Anything from the first plan's P3/P5: still waiting on test results.
