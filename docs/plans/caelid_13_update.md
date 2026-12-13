# Big update after caelid_11 / caelid_12 (2026-12-13)

## What the runs show (per 20 min, from events.jsonl)
| Run | Changed vs caelid_10 | Champion | No-random median at 1h40-2h | Notes |
|---|---|---|---|---|
| caelid_9 | (recall off) | 44.785 | 45.20 -> 45.07 | steady, flat after ~2 h |
| caelid_10 | baseline (recall on) | **44.645** | 44.94 -> 45.05 | best run; flat after 1h20 |
| caelid_11 | + growing mini-race 5->8 s, smoothed driver, line bursts | 44.793 | 45.27 -> 45.55 | v 6.3 -> 9.7 during the growth, median 0.3-0.5 s worse than caelid_10 |
| caelid_12 | caelid_11 + 710k replay | 46.226 | 48.35 (blew up) | v 8 -> 17 at 5.2-6.5M steps = INSIDE the 3M-6M growth |

- The earlier update (growth, bursts, smoothed driver) made the driving worse, not better. caelid_12's blow-up
  happened during the mini-race growth, so "the bigger replay caused it" was never shown (both changed at once).
- Every good run flattens after ~1h20-2h, at 5-10M steps. That is exactly where our learning rate keeps falling
  (5e-5 at 3M, linear to 1e-5 at 15M). Linesight holds 5e-5 until 12M.
- The learner is the limit: 39 updates/s, busy 98-99 %, reuse x14.3 of x16 (GTX 1650).
- Our learner differs from Linesight's (current main, checked 2026-12-13) in: Adam without weight decay (Linesight:
  RAdam + weight decay lr/50 every update), no target self-loss clamp (Linesight: ratio 4), LR schedule (above).
  Linesight's shrink-and-perturb reset exists but is off in its config.

## Parts (each its own agent + worktree branch; I merge)
1. **P1 Linesight learner** (iqn.py: optimizer creation, `learn_step` loss/LR, `LR`): setting `iqn_learner`
   "linesight" for NEW IQN runs (iqn.json `learner`; missing = "classic" = today's code, byte-identical):
   RAdam (eps 1e-4), decoupled weight decay lr/50 per update on the online net, target self-loss clamp (ratio 4,
   EMA 0.99 of the typical self loss), LR held at 5e-5 from 3M to 12M then to 1e-5 at 15M.
2. **P2 Plateau kick** (iqn.py: learner flag handling + main-loop trigger): setting `iqn_kick_flat_min` (default 45,
   0 = off, all IQN runs): when the no-random median of the last 20 min has not improved by 0.05 s for that many
   minutes (after 5M steps), the learner does a shrink-and-perturb: online net 1 % toward a fresh net, last layers
   of both heads 20 % toward fresh (Linesight factors 0.01 / 0.8), target net untouched, optimizer state kept; at
   most once per 60 min; log + event k=kick. Flag file `KICK` (like ROLLBACK).
3. **P3 Faster learner** (iqn.py: replay sampling / PER / data path only, not the loss): profile `learn_step` on the
   real GPU (tests/bench_learner.py) and remove host-side costs (PER cumsum + sampling, sample_raw copies,
   numpy target math) with identical results (bench_learner 0 difference). Goal: >= 48 updates/s at hid 512.
4. **P4 Run timeline** (new timeline.py + cli.py hook): `python tm_ai.py timeline <run> [<run> ...]` prints and
   saves (runs/_timeline.txt) the per-20-min table above: steps, no-random laps finished / median / best, test
   best / median, v, value loss, per resume segment. Judging runs by the median, not the champion.
5. **Me: defaults back to the proven setup** for new runs: `iqn_minirace_end_s` 0, `iqn_burst` 0, `iqn_ema` 0
   (all stay as settings; running runs keep what they have via iqn.json / config), keep refill, replay vs RAM, the
   blow-up guard. Dashboard rows for the new settings, CLAUDE.md, merge, all tests, fake IQN run, old-run resume.

## Recommended next run: caelid_13
Fresh IQN v1 run, caelid_10's settings (recall on, 7 cars, 41x4, 300k replay, mini-race 5 s, test every 40 laps)
with the new defaults: Linesight learner on, plateau kick 45 min, no growth / bursts / smoothed driver.
Compare with `python tm_ai.py timeline caelid_10 caelid_13`: the no-random median after 2 h must beat 44.95 s.

Rules kept: pure AI learning, old runs resume byte-identical, PPO untouched.
