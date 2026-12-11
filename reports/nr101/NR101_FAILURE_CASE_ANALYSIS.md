# NR-101 Failure Case Analysis

Paired case-level results are stored in `reports/nr100/NR100_CASE_LEVEL_RESULTS.json` and `reports/nr101/NR101_*.json`.

## Summary of Paired Behavior

1. **Abstention Calibration Shift (`nr092_ep3` -> `nr097_best`):**
   - `nr097_best` learned to emit `"I don't know; no ... was provided."` when `p_gen -> 1.0`, raising NR-093 `abstention` from `4/15` to `15/15` and NR-097 `abstention` from `0/200` to `45/200`.
   - However, this same abstention reflex misfires on `delayed_recall` (`12/200` vs `49/200` for `nr092_ep3`) whenever distractor turns push `p_gen > 0.85`.
2. **Partial Multi-Token Suffix Copying:**
   - On `nr097_best`, failed cases frequently end with `.41` (the final digits of `WD-1241`), showing that the model occasionally activates copying only at the end of an abstention sentence.
