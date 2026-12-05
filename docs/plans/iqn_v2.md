# Next prompt — IQN v2: catch up with the real-game AI (all maps, skill maps first)

Written 2026-11-28. Reviewed the repo at commit 5cbb58e against two videos by Userllivxk:
"Trackmania AI Climbs Deep Dip 2" (EQyxfvucGP4) and "Trackmania AI beats current Egypt 2026 world record
(1:07.734) -0.623" (_TPoFhmr1Wo). Only the titles could be read; the method is unknown — most likely
Linesight-style (IQN + camera image), which is the known recipe behind WR-beating Trackmania AIs.
Supersedes the Deep Dip-only plan in `claude/next_prompt_tower_mode.md` (its frontier starts are folded in here).
**Breaks the feature freeze** — only if Kris says so. New runs only; every old run resumes unchanged.

## Why ours loses (from the code, biggest first)
1. **It can't see the track.** 41 lidar rays (one flat 180° fan + 4 down + 5 up) plus a route preview. Linesight
   drives from a camera image through a CNN. On skill maps (bumps, wallrides, tech, platform, gaps, narrow blocks)
   a flat fan misses almost everything that matters. tickgym has no camera, but `Lidar.directions(yaws, pitches)`
   can cast a 2D grid of rays = a depth image.
2. **Too many actions for Q-learning.** IQN picks from 21 steer levels × 3 throttle = 63 (up to 41 × 4). Linesight
   uses 12 keyboard actions (no steer / full left / full right × gas, coast, brake, gas+brake). Every extra action
   splits exploration and slows learning.
3. **Small network, small memory.** MLP 256 wide for ~600 inputs, replay 300k. Linesight-class nets are much wider
   with a CNN in front, trained on a GPU, with millions of experiences.
4. **Too much machinery.** Section fallback, ghost, VCPs, novelty, hit ramp, lap cuts, own-line switching, 5 reward
   presets. Each one is reasonable; together they make the target move and nothing can be diagnosed.
   Real evidence: friend's 23 h IQN 20.237 vs PB 19.967, flat for 5 h.
5. **Skill maps without a PB file have no good line** (checkpoint centres only) and **falls are nearly free**
   (backward jump capped at -10 m, env.py ~949).
6. **tickgym's real advantage is not measured.** Savestates + deterministic + many cars faster than real time
   should mean far more laps per hour than a real-time game AI. No number tells us if we actually get that.

## The prompt (for Claude Code in the repo)
Add `algo: "iqn2"` (new runs only; `iqn` and PPO untouched). Keep it LEAN: reuse CarPool, SharedReplay, learner
process, tester process, mini-races, PER, LR/gamma schedules from iqn.py.

1. **Depth camera input.** Ray grid in the car frame: 32 yaw (−60°..+60°) × 10 pitch (+15°..−35°), range 150 m
   (setting `cam_w`/`cam_h`/`cam_fov`). Per ray: distance/range (1 = no hit) and a coarse surface class
   (road / ice-snow / dirt-grass / wall-other). Input = 2-channel image → CNN (conv 16-32-64, stride 2,
   LeakyReLU) → concat with the float inputs (car state, wheels, last actions, 40-point route preview,
   time-left) → MLP 512 → IQN dueling heads. Benchmark the ray-grid cost with `bench` first; if TICK is slow at
   320 rays, scan the grid every 2 steps (`lidar_every` logic) and say what it costs.
2. **Keyboard action set** `iqn2_actions: "keys12"` (default) = Linesight's 12 actions; `"analog"` keeps
   21×4 for later comparison.
3. **Size:** replay 1M (float16, images uint8), batch 512, GPU learner if present; warn clearly on CPU-only.
4. **Rewards fixed and minimal:** progress metres along the line − time cost per step, finish bonus, and the
   give-up cost. Falls: backward progress paid back in full (no −10 m cap). No ghost, VCPs, novelty, hit ramp,
   section fallback, own-line switching, lap cuts inside mini-races. Frozen in rewards.json.
5. **Line:** PB file trace if given (never imitated); otherwise, and on maps with < 2 checkpoints, the line =
   the AI's own furthest drive so far, rebuilt when the furthest point moves ≥ 20 m.
6. **Frontier starts (savestates = our edge):** snapshots every 2 s along the furthest/best drive; 50 % of
   training laps start there, picked toward where laps fail (reuse `start_focus`), with the existing random
   shake; 10 % start just after a recorded fall/crash so it learns recovery. Works before any finish.
   Tests always drive the full map from the start, no restores.
7. **Throughput report** every 5 min: laps/hour, game seconds simulated per real second, learner updates/s,
   GPU/CPU busy. This is the number that should beat a real-time AI.
8. **A/B benchmark** `python tm_ai.py ab --maps <normal>,<skill> --hours 2`: same machine, same clock, `iqn`
   vs `iqn2`; table of best time / furthest progress per map at 30, 60, 120 min. Dashboard: show the table.

Tests on the fake tickgym: ray grid shape + CNN forward pass, keys12 mapping, frontier starts before a finish,
falls cost more than standing still, old `iqn` and PPO runs resume with identical first actions, `ab` runs end
to end with a 1-minute limit. Then update CLAUDE.md, commit, push.

## How Kris tests it
1. `python tm_ai.py bench` with the camera on → send laps/hour.
2. `ab` on one normal map he has a PB on + one skill map, 2 h each → send the table.
3. Decide from the numbers: keep, tune the camera size, or try `analog`.

---
# Execution plan (tasks)
Spec = the prompt above. Tests: `python3 tests/test_iqn2.py` (unit, fake tickgym) + fake-train smoke runs.

### Task 1: algo "iqn2" + settings + keys12 actions
config accepts `algo: iqn2` and new keys (`cam_w` 32, `cam_h` 8, `cam_fov` 120, `iqn2_actions` "keys12",
`frontier_p` 0.5); cli dispatches iqn2 to iqn.py; env treats iqn2 as IQN; keys12 = steer [-127,0,127] x 4 modes.
Test: keys12 action count 12 and full-lock steer values; config round trip.

### Task 2: depth camera rays
iqn2 env appends a cam_w x cam_h ray grid (yaw -fov/2..+fov/2, pitch +15..-35, 150 m) to the lidar; obs gains
the distance channel (in the lidar block) + a surface channel (vocab slot / 16, 0 = no hit) at the end.
Test: obs length = old + 2*W*H; iqn env obs unchanged.

### Task 3: IQN2 network
`IQN2Net` (CNN 16-32-64 on the 2-channel image, MLP 512, dueling IQN); `make_net(meta)` used by learner,
tester, acting copy, drive; iqn.json stores arch + cam; norm only on float inputs. iqn2 default replay 500k.
Test: forward shape, gradient flows to conv, old IQNNet unchanged.

### Task 4: fixed minimal rewards + lap rules for iqn2
New iqn2 runs freeze rewards.json preset "iqn2" (minimal, ghost 0, hit 0, legacy 0); backward progress paid in
full; no behind-ghost cuts, no section fallback, no own-line switching.
Test: fall costs the full backward metres for iqn2, capped 10 m for iqn.

### Task 5: frontier starts + line from the furthest drive
Training laps that get further than the frontier write frontier_actions.json (prefix of the start + lap actions);
iqn2 builds start points from it before any finish (frontier_p of laps); maps without a PB and < 2 checkpoints
get the line from the furthest drive (rebuilt when it grows >= 20 m).
Test: frontier file written; starts built before a finish; fake train run.

### Task 6: throughput report
5-min line + prof event: laps/hour and game seconds simulated per real second.

### Task 7: A/B benchmark command
`tm_ai.py ab --maps a,b --minutes N`: runs iqn and iqn2 one after the other per map, table of best time /
furthest progress at checkpoints in time -> runs/_ab/<stamp>.json + printed table.

### Task 8: docs + dashboard option
CLAUDE.md section, dashboard algo option "iqn2" + new settings in F/SECTIONS; node --check; py_compile.
