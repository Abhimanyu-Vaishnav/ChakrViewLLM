# NR-119 Forensic Report: Checkpoint Regression Audit

**Mode:** Read-Only Forensic Investigation (`0` optimizer steps, no weight modifications)  
**Branch:** `exp/cbr-01-conversational-breakthrough`

---

## 1. Protected Checkpoint Hashes (`checkpoint_provenance.json`)
- `nr097_best`: `ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f` (`VERIFIED`)
- `nr111_best`: `df8ac9d196590eb81c1a5188a6b515b0d3604cb9903e3c58b57538cfd0109d6f` (`VERIFIED`)
- `nr118_best`: `caa746bcf1e043cc90661c3313484f653f81a98adfe9f2c4a7f49fa9de2f451f` (`VERIFIED`)

## 2. Parameter-Level Diff (`parameter_diff.json`)
- `frozen_max_abs_diff = 0.0` (all `backbone`, `q_proj`, `k_proj` parameters 100% unchanged).
- `model.copy_head.gate_proj.weight`: `max_abs_diff = 0.008419`
- `rel_gate.proj.weight`: `max_abs_diff = 0.008004`

## 3. Root-Cause Assessment (`MULTIPLE_INTERACTING_CAUSES`)
1. **`GENERATION_GATE_CALIBRATION_DRIFT` (High Confidence):** `first_p_gen` collapsed to `0.7642` (`B_1_irrel`), `0.1229` (`C_2_irrel`), and `0.3269` (`D_superseded`), forcing wrong-ID copying.
2. **`TRAINING_OBJECTIVE_IMBALANCE` / `RELEVANCE_GATE_OVER_SUPPRESSION` (High Confidence):** `rel_neg_tokens = 5,811` vs `rel_pos_tokens = 4,530` pushed `rel_gate` to score `E_relevant` (`0.3463`) lower than `C_2_irrel` (`0.7816`).

## 4. Smallest Recommended Next Experiment
Evaluate **pure inference-time `p_gen` threshold/bias calibration** on `nr097_best` or `nr107_best` (no training) before any further `rel_gate` training.
