# Update 3 plan (2026-12-16 evening, v3 after critique rounds 1 + 2)

**In Trackmania terms:** after the height fix, the car no longer cheats via the lower road. Now it flies off the
outside of the turn after the start ramp at ~265 km/h, every lap. No code change teaches it that turn; the fix is a
**fresh run (Saphire_2)** with full exploration, plus a fallback setting (line bursts) if that stalls. The two small
code changes only end a lap soon after a fall and make the logs say which start points fail.
**Order:** don't resume `Saphire`. Start `Saphire_2` once this update is merged (I'll say when). The TICK Gym-page update (car select, tuning editor, rays JSON) gives tm_ai nothing usable today.

Base: `claude/project-thread-w86nbj` at 6c424e0 (= Kris's tm-ai folder). Feature freeze: fixes / simplification /
tuning only. Pure RL: no PB inputs, no bruteforce, no TAS.

## 1. What the last Saphire session shows (19:16 -> ~19:50, resumed at 13.69M steps, height fix on)

- 15,115 laps; 12,684 from the spawn, 0 finished, 1-2 per 2000 past CP1. Exploitation laps: median furthest
  progress 215 m. Spawn laps end at 196 -> 220 m (median, rising slowly), 95 % "no progress".
- Real-game trace of the net on a copy: on the line up the ramp (line 1218 -> 1226 m) at 260-275 km/h, then wide in
  the next turn (8 m off at 136 m, 14 m at 180 m), off the outside at ~220 m, lands on the road 19 m below. PB speed
  through there: 265-300 km/h, so the turn is takeable at that speed. Wheels are on asphalt (id 16, a known slot)
  the whole way: the "other" surface ids (3, 12, 62) are NOT involved.
- Paid progress stops at 224 m (~4.7 s into the lap); the lap ends "no progress" ~4 s later (~8.7 s).
- Mid-track starts work: 2,431 laps, 147 finished. Fail rate per section now
  0.98 / 0.23 / 0.53 / 0.11 / 0.14 / 0.47 / 0.53 / 0.81 (before the fixes 0.98 / 0.55 / 0.51 / 0.28 / 0.27 / 0.62 /
  0.66 / 0.67). Lap events only say `mid` 0/1, so we can't tell whether starts placed BEFORE the turn (start points
  every 2 s of the PB: one lands at ~40-165 m, the next at ~165-370 m) also fail it.
- Exploration is at its floor (eps 0.03 since 3M steps), the net spent ~13M steps on the two loopholes, and its
  learning rate is already falling from 5e-5 towards 1e-5 (reached at 15M steps): the old net learns too slowly now
  to unlearn them.
- The plateau kick never fires here (it needs 30 finished no-random spawn laps). Not fixing that now (section 5).

## 2. The TICK Gym-page update

- Car select, tuning editor (curves too) and ray copy/import are TICK app features. Python tickgym is still 1.2.0
  (Dec 3; `open_map(path, laps=None)`, `connect(telemetry, lidar=None, timeout=60.0)`: no car or tuning argument).
  Kris's PC: TICK 3.5.0, tickgym 1.2.0.
- A different car or edited tuning = different physics = not a time on the real map. tm_ai never uses them.
- Ray layouts as JSON: importing them = a new input layout = feature freeze. Backlog. (Possible later use: Kris
  views our ray fan in Gym > Rays to see what the car "sees" in this turn.)
- `Vehicle.car` is already in telemetry; car-switch maps would need it as an input: backlog.
- Risk: tickgym raises `SchemaMismatchError` when TICK and tickgym don't match. At start-up the run already stops
  with "car 1 could not start: SchemaMismatchError: ...", which is clear enough. Only updating TICK in the middle of a
  run gives a vaguer stop. R2 avoids that; no code.

## 3. What Kris should do (no code) - the real fix

- **R1: start a NEW run on Saphire** (`Saphire_2`): exploration restarts from fully random, full learning rate,
  correct rewards from step 1, no loophole laps in its memory. Keep `Saphire` as backup. One check, after 1 h: the
  red "ended before checkpoint 1" hint has stopped and section 1's fail rate (sections table) is below 90 %.
- **R1b if it is still stuck at that check:** Settings > "Line bursts (IQN)" 0 -> 0.5, then resume. That spends half
  of the random driving on 0.3-1 s steering runs off the AI's own line, which is what this turn needs (a different
  line held for ~1 s); single random 50 ms inputs almost never add up to that. Picked up on resume, no code.
- **R2:** update TICK and tickgym together, never one alone.

## 4. Code changes (small; each its own commit + test)

### C1. Lap ends 1 s after the car lands below the line (`fall_end_s` 1.0, 0 = off; all runs, a deliberate rule fix)
Gain (honest): on today's Saphire lap the fall is detected ~5.2 s in and the lap ends ~6.2 s instead of ~8.7 s:
~1.4x more spawn laps through the turn per hour, and ~30 % fewer lower-road steps filling the replay memory. Same lap value for IQN (end code 2 = time cost for the rest of the
mini-race, which the 4 s of "no progress" also paid).

### C4. Lap events say where a mid-track lap started (view only)
Lap events get `s0` (m along the line where the lap started; 0 = spawn). Next review can see whether starts before
the turn fail it.

### For the agents (exact spec)

General: each agent works in its own git worktree from 6c424e0 on branch `u3-a` / `u3-b`; tests only in temp copies;
never read-write or cd into C:\Users\Kris\Documents\tm-ai (live training). Commit with the Co-Authored-By line; do
NOT push or merge. Add one CLAUDE.md bullet next to the related existing one. `python -m py_compile *.py` + own
test must exit 0. Standing rule: with a new setting at its "off" value, behaviour must equal 6c424e0.

**Agent A: C1 (env.py, config.py, dashboard.html, rewards.reward_notice, CLAUDE.md, tests).**
- env.py `_progress` (~:968): keep `self.off_dy = abs(...)`; add `self.off_dy_s = float(pos[1] - pts[j][1])`
  (signed; negative = car below the line); set 0 where `off_dy` is reset (~:969 and the __init__ line after :336).
  With no line, `off_dy_s` stays 0 (never a fall).
- Fall counter `self.fall` (ticks), reset in reset() next to `self.far`. Per step: if `fall_end_s` > 0 and
  `held` (the existing hypot > NEAR_LINE test, so it never fires while progress is still paid) and
  `self.off_dy_s < -self.NEAR_LINE`: if any wheel has ground contact (`t.wheels.contact`) `self.fall +=
  self.ticks`, else leave it unchanged (bounces after landing must not restart the count); not below / not held ->
  `self.fall = 0`. Also only when progress_on_line_only is on (it needs `held`).
- In the end chain, after the stuck branch (~:1350): `elif self.fall_end_s > 0 and self.fall >= self.fall_end_s *
  100:` -> terminated, `end = "stuck"`, why `"fell"`, `r["end"] = -(W["w_stuck"] + give_up)` exactly like the
  stuck branch (IQN gets end code 2 through end "stuck"). rewards.py unchanged.
- Measure first: before choosing the 15 m / 1 s constants, check on the fake with a ramp-above-lower-road line that
  the 3D-nearest matched point (window [di-10, di+150]) does not slide onto lower line points and hide the fall;
  if it does, measure dy against the horizontally nearest point in that window instead.
- config.py DEFAULTS `"fall_end_s": 1.0` after `progress_on_line_only`; dashboard.html F
  `fall_end_s:['End lap after a fall (s)','Seconds the car may sit more than 15 m below the target line (on the
  ground) before the lap ends. 0 = off.','number',{min:0,max:5,step:0.5,more:1}]` right after
  `progress_on_line_only` in F and in its SECTIONS list. rewards.reward_notice: one line when on.

- tests/test_fall_end.py (patched `_progress` like tests/test_on_line_only.py, plus wheel contact): 20 m below +
  contact ends on exactly step 20 at 50 ms with why "fell"; 20 m below without contact never ends; 14 m below never;
  20 m above never; `fall_end_s` 0 never; progress still paid (held False) never; below 0.5 s, 0.2 s airborne,
  0.5 s again -> ends (bounce). Re-run tests/test_on_line_only.py.
- Champion safety harness (scratch script, not committed): `replay_champion` steps `env.g.step` directly, so lap
  rules never run there. Instead replay each existing `champion_actions.json` (caelid runs, copies only) through
  `env.g.step`, after each step call `env._progress(pos, taken)` and evaluate the fall condition (held, signed dy,
  contact, bounce rule); report any run where it would hold for >= 1 s. Must be none. Needs the real game: the
  integrator runs it.

**Agent B: C4 (env.py info dict only, iqn.py, train_ppo.py, CLAUDE.md, tests).**
- env.py: save `self.start_s` in reset() (= `self.cov_s0` for a mid-track start, 0.0 from the spawn; never index
  `self.starts[self.start_i]` during the lap: the reset fallback can empty `starts`); lap info dict (~:1377)
  `"start_s": round(self.start_s, 1)`. Lap events in iqn.py (~:1609) and train_ppo.py (~:566) add
  `s0=int(round(info.get("start_s", 0)))`.
- Test tests/test_start_s.py: a fake IQN run (TMAI_IQN_WARMUP=3000, 1 min, a pb_file so mid-starts begin at once)
  writes lap events with `s0 > 0` for every mid lap and `s0 == 0` for every spawn lap.

**Integrator (me):** merge A then B (both touch env.py in different places); py_compile; both tests + test_on_line_only; the champion safety harness on the real game; PPO fresh + resume and IQN
1-min smoke (CLAUDE.md recipe); node --check of the dashboard script; every DEFAULTS key in F and one section;
push to `claude/project-thread-w86nbj`; merge into Kris's folder only after he
stops training.

## 5. Not doing (and why)

- Car / tuning changes, ray import: section 2.
- Version-clash message (was C3): the start-up error already names it; R2 avoids the mid-run case.
- Plateau kick for runs that never finish: the fresh run (R1) and the eps tuning (R1b) come first; a 1 % shrink of a
  13.7M-step net is unlikely to undo its habit, and a progress-median kick would fire every hour on a stuck run.
  Revisit only if Saphire_2 stalls after R1b.
- Extra start points before the turn: spawn laps already reach it ~360 times a minute; C4 tells us if more help.
