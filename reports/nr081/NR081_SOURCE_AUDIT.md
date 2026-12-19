# NR-081 Source-Code Forensic Audit
- **Verified Gate Semantics (`pointer_copy_head.py`):** $P_{\text{final}}(v) = p_{\text{gen}} P_{\text{vocab}}(v) + (1 - p_{\text{gen}}) \sum_{j: \text{src}[j]=v} P_{\text{copy}}(j)$.
  - `p_gen = 1.0` → pure vocabulary generation.
  - `p_gen = 0.0` → pure pointer copying.
- **Gradient Flow:** `PointerCopyGateHead` is fully differentiable; `p_gen` and `copy_attn` receive gradients from `lm_loss`, `gate_loss`, and `attention_loss`.
