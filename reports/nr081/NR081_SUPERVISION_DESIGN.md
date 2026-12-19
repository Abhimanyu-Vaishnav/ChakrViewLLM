# NR-081 Supervision Design
- **Total Loss:** $\mathcal{L} = \mathcal{L}_{\text{LM}} + \lambda_{\text{gate}} \mathcal{L}_{\text{gate}} + \lambda_{\text{attn}} \mathcal{L}_{\text{attn}}$ (`lambda_gate = 0.5`, `lambda_attn = 0.5`).
- **Gate Target:** `0.0` for valid non-special, non-abstention tokens present in `src_mask`; `1.0` otherwise.
- **Attention Target:** Normalized uniform distribution over all matching source positions in `src_mask`.
