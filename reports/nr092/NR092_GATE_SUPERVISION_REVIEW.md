# NR-092 Gate Supervision Review
- Reuses verified `compute_copy_gate_and_attention_loss(..., lambda_gate=0.5, lambda_attn=0.5)` from NR-081/NR-091B.
- `p_gen = 1.0` = vocabulary generation, `p_gen = 0.0` = pointer copying; `BOS=0`, `EOS=1`, `PAD=2`, and `is_abstention=True` excluded from copy supervision.
