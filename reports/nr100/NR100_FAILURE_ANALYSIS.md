# NR-100 Case-Level Failure Analysis

**Artifact:** `reports/nr100/NR100_CASE_LEVEL_RESULTS.json`

## 1. Key Findings

1. **NR-097 Gains Are Driven by Abstention & Local Multi-Entity/Correction:**
   - On NR-093, `nr097_best` improved `abstention` from `4/15` to `15/15` (`+11`), accounting for 100% of its NR-093 gain (`29/200` -> `40/200`).
   - On NR-097 held-out, `nr097_best` improved `abstention` (`0/200` -> `45/200`), `correction` (`108/200` -> `129/200`), and `multi_entity` (`109/200` -> `126/200`).
2. **NR-097 Regressed on `delayed_recall` and `immediate_copy`:**
   - `delayed_recall` dropped from `49/200` (`nr092_ep3`) to `12/200` (`nr097_best`, `-37`).
   - `immediate_copy` dropped from `142/200` (`nr092_ep3`) to `129/200` (`nr097_best`, `-13`).
   - Net `exact_match` on NR-097 held-out actually decreased slightly (`408/800` -> `396/800`).
3. **Unseen Phrasing / Multi-Turn Generalization Remains Unsolved (`0/160` on NR-093):**
   - Neither `nr092_ep3` nor `nr097_best` solved a single `exact_match` case on NR-093 (`0/160` for both).
