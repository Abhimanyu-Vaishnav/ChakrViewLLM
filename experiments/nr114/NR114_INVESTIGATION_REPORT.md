# NR-114 Investigation Report: Relevance-Aware Abstention Validation

**Status:** `MULTIPLE_INTERACTING_FAILURES`  
**No training performed | No optimizer steps performed | No checkpoint modified | Protected hashes verified | FactStore disabled | Retrieval disabled**

---

## 1. Protected Checkpoint Hashes
- `nr097_best`: `ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f`
- `nr111_best`: `df8ac9d196590eb81c1a5188a6b515b0d3604cb9903e3c58b57538cfd0109d6f`

## 2. Tensor-Level Parity (`experiments/nr114/tensor_parity_report.json`)
- `max_abs_diff_p_mix`: `0.0`
- `all_masked_sum`: `0.0` (`all_masked_has_nan = false`)

## 3. 40-Case Abstention Comparison (`experiments/nr114/abstention_case_comparison.json`)
- `nr097_best`: `6 / 40` passed
- `nr111_best` (repaired): `0 / 40` passed, `40 / 40` `copied_wrong_id`, `mean_first_p_gen = 0.7403`, `mean_max_rel = 0.7084`, `mean_p_vocab_I = 0.0`

## 4. Controlled Distractor Analysis (`experiments/nr114/distractor_analysis.json`)
- `A_no_id`: `first_p_gen = 0.9920`, `max_rel = 0.5697` -> `"vtra code provided."`
- `B_1_irrel`: `first_p_gen = 0.9544`, `max_rel = 0.5662` -> `"CR-4821"`
- `C_2_irrel`: `first_p_gen = 0.3437`, `max_rel = 0.8658` -> `"HZZ-9034222"`
- `D_superseded`: `first_p_gen = 0.8133`, `max_rel = 0.7938` -> `"CR-9999"`
- `E_relevant`: `first_p_gen = 0.9201`, `max_rel = 0.5531` -> `"WD-1241"`

## 5. Root-Cause Verdict
- **Primary Cause 1 (`GENERATION_GATE_CALIBRATION_FAILURE`):** `mean_first_p_gen` collapsed to `0.7403` (`0.3437` with 2 distractors), forcing copying over abstention.
- **Primary Cause 2 (`RELEVANCE_GATE_CLASSIFICATION_FAILURE`):** `ExperimentalRelevanceGate` outputs higher relevance on irrelevant/superseded distractors (`0.8658` / `0.7938`) than on relevant identifiers (`0.5531`) because `abstention` had `rel_targets = -1.0` in `train_nr111.py`.
- **Recommended Next Diagnostic Milestone:** Audit token-level `rel_targets` assignment on `abstention` hard negatives (`rel_targets = 0.0` on irrelevant identifiers) before any future training.
