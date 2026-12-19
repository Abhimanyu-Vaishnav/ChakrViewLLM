# NR-102 Next Experiment Proposal

**Primary Hypothesis:** Adding explicit copy-gate supervision (`BCE(p_gen, target_p_gen)`) on multi-turn distractor-heavy `delayed_recall` and unseen-phrasing examples—paired with a distractor-turn curriculum—will prevent `p_gen` from collapsing to `1.0` under distractors and recover `delayed_recall` without losing `abstention`.

- **Measurable Success Criteria (on NR-100 canonical evaluator):**
  1. NR-097 `delayed_recall` >= `100 / 200` (up from `12 / 200`).
  2. NR-093 `exact_match` >= `40 / 160` (up from `0 / 160`).
  3. NR-093 `abstention` >= `12 / 15` (preserving `nr097_best` calibration).
- **Expected Regressions / Risks:** Slight risk of over-copying on `abstention` if `p_gen` loss weight is too high.
- **Compute Budget:** 1 controlled SFT run (3 epochs, RTX A1000 6GB, ~15 min).
- **Rollback Criteria:** If `abstention` drops below `10/15` on NR-093 or `locked_200` regresses below `140/200`, revert to `chakr_38m_nr097_best.pt`.
