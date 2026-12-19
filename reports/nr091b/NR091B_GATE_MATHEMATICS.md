# NR-091B Gate Mathematics
- $P_{\text{final}}(v) = p_{\text{gen}} P_{\text{vocab}}(v) + (1 - p_{\text{gen}}) \sum_{j:\text{src}[j]=v} P_{\text{copy}}(j)$
- `p_gen = 1.0` → vocabulary generation; `p_gen = 0.0` → pointer copying.
- `compute_copy_gate_and_attention_loss()` excludes `BOS=0`, `EOS=1`, `PAD=2`, and `is_abstention=True` from copy supervision.
