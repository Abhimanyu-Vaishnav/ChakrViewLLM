# NR-092 Final Evaluation Metadata Integrity Report

1. **Enforced Selector Requirements (`experiments/nr092/select_nr092_checkpoint.py`):**
   - Requires `checkpoint_path`, `ckpt_sha256`, `suite_version`, `factstore_enabled`, `locked_200`, `nr083_100`, `nr086_phrasing`, `val_loss`.
   - Recomputes SHA-256 from `checkpoint_path`; rejects missing files and hash mismatches.
   - Requires `suite_version == "nr092_eval_v1"` and `factstore_enabled is False`.
   - Rejects missing, boolean, or non-finite (`NaN`/`Inf`) metrics.
   - Preserves thresholds (`locked_200 >= 150`, `nr083_100 >= 45`, `nr086_phrasing >= 15`) and returns explicit rejection reasons when no candidate qualifies.
2. **Test Results (`experiments/nr092/test_nr092_readiness.py`):**
   - **`NR092_METADATA_INTEGRITY_TESTS: PASS`** (covers all 11 synthetic positive/negative/immutability cases).
3. **Training Status:** **`TRAINING_NOT_LAUNCHED`**
