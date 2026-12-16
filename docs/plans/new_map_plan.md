# tm-ai improvement plan after caelid_13 (2026-12-16)

Rules kept: pure RL (no PB inputs, no bruteforce, no TAS polish), feature freeze (fixes + tuning only),
smallest change first, existing runs resume unchanged. Training on this PC is not touched: all code is written in a
separate git worktree and pushed to `claude/project-thread-w86nbj`; Kris pulls it when he stops a run.

## 1. Where we are (measured, not guessed)
- **caelid_13**: champion 44.178 vs PB 44.047 (+0.13 s). No-random median went flat at ~44.35 from ~3 h 50, the same
  time the learning rate reached its 1e-5 floor (15M steps). Its best training lap was 44.156, so champion tests no
  longer miss the fast laps (that was a caelid_6 problem). The plateau kick never had its chance: the run was
  stopped 37 min into the flat, the kick waits 45 min.
- **Saphire** (new map, running since 15:53, IQN v1, PB 40.141 by josh1248, 8 checkpoints):
  - 24,000 laps in 1 h. Only 3 of ~20,000 laps from the spawn ever got through CP1 (`sections.json` `full`),
    all in minutes 2-3. Since then ~88 % of spawn laps end with exactly 388.7 m of progress (= CP1 + 5 m, the
    progress clamp, env.py:940), rule "no progress", 50-120 m off the line (median per 2000 laps), 40-250 km/h at the
    end, around x 800-900 / z 500-600. No trend in an hour.
  - Laps started from the PB's states later on the map do finish (63 finishes, 40.2-40.6 s incl. the PB's head
    start), so the rest of the map is learnable. CP1 from the spawn is the wall.
  - Champion tests cannot start until one full lap from the spawn finishes, so the run gets no champion, no ghost of
    its own and no exploitation feedback at all.
  - The PB averages ~580 km/h (6.4 km in 40 s); at 50 ms steps the car moves ~8 m per decision.
  - Action gaps (best vs 2nd action) shrank from 0.003 to 0.0005: the net sees almost no difference between
    actions, typical when every lap ends the same way.
  - The shared surface vocabulary is full: Saphire's materials 3, 12 and 62 all read as "other".
- Nothing tells Kris this: the existing stuck hint fired once at 47 s (laps stuck at the spawn) and never since,
  because it needs 80 % of laps within 30 m of one spot and Saphire's lap ends are spread over ~150 m.

## 2. Ideas from tm-ai-trainer (github.com/Axtr0-AI/tm-ai-trainer)
| Idea | Verdict | Why |
|---|---|---|
| Fairer champion tests: average 8 staggered starts, promote only with >= 10 ms margin | Not now | caelid_13's champion matched its best training lap (44.178 vs 44.156); `promote_min_finish` already blocks lucky one-off champions. Our tests replay deterministically, so a 1 ms gain is real. Revisit if a map shows champion tests far slower than no-random laps. |
| Evolution step that tunes steering for lap time | Never | That is input bruteforce / TAS polishing (rule). |
| Replay buffer on the GPU (~30 % faster learner there) | Not now | Measured here: the GPU math alone tops out at ~44 updates/s (GTX 1650), Saphire already runs 41.3/s with page-locked batches, so the most it could give is ~7 %. |

## 3. The plan

### P1. Watch the AI's failing lap in TICK (fix, view only) — CODE NOW
Why: Kris is a TAS player; one look at the lap in the game tells more than any statistic (wall, jump, ice, too fast
into a turn, CP1 gate missed).
- `iqn.drive`: when there is no champion (no `champion_actions.json` and no `champion.pt`), drive `latest.pt`
  greedily (no epsilon). latest.pt is a dict: load `d.get("ema") or d["net"]` (the weights the cars drive). No new
  flag (`--model` exists but is PPO-only; not needed for this).
- Write `latest_play.txt` with the inputs even when the lap does NOT finish, and say where it ended
  ("ended 'stuck' after checkpoint 0 at x=.. z=.., 7.4 s -> latest_play.txt"). Time from `info["race_ms"]`/tick,
  never `rec.finish_ms`. `play.txt` / `play_result.json` are NOT written on this path (the dashboard would show
  "champion did not reproduce").
- Does not touch training, rewards or inputs. ~20 lines in `iqn.py`. PPO's `drive` is left alone.
- Test: fake tickgym, a fresh short IQN run without a champion -> `drive` writes latest_play.txt and no
  play_result.json; a run with a champion still replays the champion exactly.

### P2. Say when the run is stuck at one checkpoint (fix, log only) — CODE NOW
- `StuckWatch`: keep the last 200 laps from the spawn (`mid` 0) separately; its own check, independent of the
  30 m-spot test: none of them finished and >= 80 % ended with the same `cp` (any end reason) -> log once per
  10 min, only after the watch is 15 min old (every new run starts stuck at the spawn):
  "Hint: 98% of the last 200 laps from the start line ended before checkpoint 1 (median end x=.. z=..). Watch
  one with `python tm_ai.py drive`." (`cp` + 1; base runs add the map name from `info["map"]`.)
- The log line is red on the dashboard already (it contains "Hint"). ~15 lines in `env.py`.
- Test: unit test with mocked time feeding 200 spawn-lap infos spread over 150 m, all cp 0 -> one hint after
  15 min, none before; one finished lap in the window -> no hint.

### P3. Saphire: settings to try after watching the lap (no code, Kris decides)
Pick by what the lap shows; change one thing per run and judge with `python tm_ai.py timeline Saphire`.
- Too fast into the CP1 turn / needs a precise line: more practice right before CP1 with
  `iqn_mid_start_p` 0.2 -> 0.4 (start points along the PB at 2 s, 4 s, 6 s already get extra weight from the
  98 % failure of section 0) and line exploration with `iqn_burst` 0 -> 0.5 (exists, off by default).
- Decisions too coarse at ~580 km/h: a fresh run with `ticks_per_step` 3 (30 ms; costs ~1.7x more steps per lap).
- Kris's own judgement as a TAS player overrides this list.

### P4. Surface vocabulary is full (needs Kris's OK: input layout change)
- 16 slots were filled by earlier maps; every new map's surfaces become "other". Going to 32 slots changes the
  input layout (new runs only for IQN; PPO converts with new weights at 0; packs need a new fingerprint +
  CODE_VERSION). Medium size.
- Evidence first: only worth it if the road Saphire drives on is one of 3 / 12 / 62. `python tm_ai.py check` on
  Saphire (when training is stopped) prints the wheel surface ids.

### P5. Later, once Saphire finishes laps (lessons from caelid_13, no code now)
- Let a plateau run at least 1 h so the plateau kick fires once; then judge it.
- If the median goes flat right when the LR reaches its floor again, A/B a later floor (a setting would be new code:
  only with that evidence).
- Mini-race 7 s instead of 5 s for long fast sections (setting exists).

## 4. Work split
- Agent A: P1 (`iqn.py`, maybe `cli.py`). Agent B: P2 (`env.py`). No shared files.
- Both in git worktrees, never in the live folder (cars restarted by `CarPool` re-import the live .py files).
- Then: py_compile all, the two tests, one short PPO resume smoke test (standing rule), CLAUDE.md lines,
  commit, push to `claude/project-thread-w86nbj` (deliberately not main/iqn2: the session's branch; Kris merges).
