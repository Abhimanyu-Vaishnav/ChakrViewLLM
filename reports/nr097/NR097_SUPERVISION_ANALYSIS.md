# NR-097 Supervision Analysis
- Reuses `compute_copy_gate_and_attention_loss()` (`lambda_gate=0.5`, `lambda_attn=0.5`), verified by `test_nr097_prep.py` (`NR097_PREP_TESTS: PASS`).
- `BOS=0`, `EOS=1`, `PAD=2`, and `is_abstention=True` are excluded from copy supervision.
- **Status:** `NR097_PREPARATION_ONLY — TRAINING_NOT_LAUNCHED`
