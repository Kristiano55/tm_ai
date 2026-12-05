# Prompt queue

Rule: fixes only until one real map beats its PB (see CLAUDE.md). Full list of older prompts: PROMPTS_TODO.md.

## Done
- 2026-12-05, branch iqn2 — caelid_3 collapse fixes: "no progress" lap end (< 5 m along the line in 4 s, all
  algorithms), why + dp4 on every lap, section failure rates steer mid-track starts, `iqn_gamma_max` 0.999 (no target
  bug found), webhook/token redacted in events.jsonl.

## Next
1. Rerun `config_caelid_iqn2.json` for ~40 min (new run name) and compare with caelid_3:
   - finished full laps per 10 min (caelid_3: 15 / 91 / 72 / 39 / 11 / 5 / 1)
   - timeouts at checkpoint 9 per 10 min (caelid_3: up to 215; should be ~0 now, those laps end "no progress")
   - `v` in upd events (caelid_3: 7 -> 125, value loss 9 -> 51); with the cap it should level off
2. If the values still climb and laps still get worse: try double-Q target selection (online net picks, target
   net values) as the next fix.
