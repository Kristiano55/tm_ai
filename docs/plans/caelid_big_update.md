# Big update after caelid_9 / caelid_10 (2026-12-10)

## What the runs show
- caelid_9 (recall off): champion 44.785, best training lap 44.611, stopped at 2 h 48.
- caelid_10 (recall on): champion 44.645 at 1 h 25 (21:37), then 1 h of nothing better; resumed today for 40 min:
  exploitation-lap median went BACK UP from ~44.95 to ~45.10 and no test beat 44.645. PB 44.047.
- Learning itself is healthy: value v flat ~6.3, loss flat ~0.15, no collapse, 97-100 % of exploitation laps finish.
  Epsilon is at its 0.03 floor since 3M steps and LR at ~3e-5: the run has converged, it is not broken.
- Two independent runs (caelid_9, caelid_10) lose time in the SAME places, sector by sector vs PB:
  S3 +0.15..0.25 s, S7 +0.15..0.25 s, S4/S8 +0.05..0.1. Same local optimum twice = systematic, not bad luck.
- Distance analysis (champion trace vs PB trace, 50 ms samples):
  - S3: from ~400 m the AI is 10-15 km/h slower than the PB and stays slower for ~900 m (~7 s) while both
    accelerate. The speed is lost just before; the price is paid for 7 s.
  - S6 -> S7 (2700-3100 m): the AI takes a line up to 23 m wide / 4 m higher than the PB, is FASTER than the PB
    there, then loses ~25 km/h at ~3075 m and is 20-25 km/h slower for ~400 m (~3.5 s).
  - Both are "fast now, slow later" trades. With a 5 s mini-race whose end is terminal, the value function
    literally cannot see anything past 5 s, so it cannot learn to give up a bit of speed now for exit speed later.
- Test-to-test spread with no new learning signal is 0.6-0.7 s (44.79 .. 45.49); action-value gaps median 0.0017:
  the greedy policy flips between near-equal actions after every weight publish (policy churn).
- Exploration is one random 50 ms action at a time (eps 0.03 + Boltzmann); that cannot find a different line
  through a whole corner, which needs a consistent deviation for 0.3-1 s.
- Resume starts learning after 20k fresh experiences: the first minutes train hard (reuse x16) on a tiny,
  one-policy replay; caelid_7 and caelid_10 both got worse right after a resume.

## Work packages (independent; each is its own branch)
1. **WP1 Longer horizon** (iqn.py learner/target, config, dashboard): new IQN runs grow the mini-race from
   `minirace_s` (5 s) to `iqn_minirace_end_s` (8 s) between 3M and 6M steps; time-left input normalised by the
   final length. Old runs unchanged.
2. **WP2 Smoothed driver** (iqn.py learner publish/checkpoint): cars and champion tests drive an exponential moving
   average of the learner's weights (`iqn_ema` 0.998 per update); learning itself unchanged. All runs, resumable.
3. **WP3 Resume refill** (iqn.py learner resume path): after a resume the learner waits until the replay memory
   holds min(buffer, 100k) fresh experiences before it learns again, and the reuse counter does not try to
   "catch up" afterwards.
4. **WP4 Line bursts** (iqn.py choose/policy, config, dashboard): part of the exploration (`iqn_burst` 0.5 of the
   random-action budget) becomes 0.3-1.0 s bursts of a fixed steering offset from the greedy steering, on normal
   training laps only; burst steps count as random for the n-step cut. All runs.
5. **WP5 Loss map** (new lossmap.py + CLI + call at the end of IQN training): where the champion / best lap loses
   time to the PB, per sector and per 50 m, with speed and line offset, and the top loss zones explained in
   Trackmania terms (entry speed vs line). View only.

Rules kept: pure AI learning (no PB input imitation; the PB is only used for analysis and start points as
before), old runs resume, every new behaviour has a setting with a plain-language dashboard entry.
Feature-freeze note: WP4 and WP5 are new features; done because Kris asked for a big update (2026-12-10).
