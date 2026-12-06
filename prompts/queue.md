# Prompt queue

Rule: fixes only until one real map beats its PB (see CLAUDE.md). Full list of older prompts: PROMPTS_TODO.md.

## Done
- 2026-12-05, branch iqn2 — caelid_3 collapse fixes: "no progress" lap end (< 5 m along the line in 4 s, all
  algorithms), why + dp4 on every lap, section failure rates steer mid-track starts, `iqn_gamma_max` 0.999 (no target
  bug found), webhook/token redacted in events.jsonl.

- 2026-12-06 — double-Q IQN target (`boot_z`): caelid_5 (21 steering levels x 4) values blew up 19 -> 346.

## Next
- 2026-12-06 — shared steering + throttle action head for new IQN v2 runs (`iqn2_head` factored).

0. New run caelid_6 = caelid_5's settings (21 steering levels x 4) with the double-Q target; compare its first 50 min
   with caelid_4 (finishes per 10 min, v / value loss). caelid_4 resumes with double-Q too.
1. Rerun `config_caelid_iqn2.json` for ~40 min (new run name) and compare with caelid_3:
   - finished full laps per 10 min (caelid_3: 15 / 91 / 72 / 39 / 11 / 5 / 1)
   - timeouts at checkpoint 9 per 10 min (caelid_3: up to 215; should be ~0 now, those laps end "no progress")
   - `v` in upd events (caelid_3: 7 -> 125, value loss 9 -> 51); with the cap it should level off
2. If the values still climb and laps still get worse: try double-Q target selection (online net picks, target
   net values) as the next fix.
