# NR-078 Architecture Design: Pointer-Generator / Copy-Gate

- **Module:** `experiments/nr078_copy_arch/pointer_copy_head.py` (`PointerCopyGateHead`)
- **Formulation:** $P_{\text{final}}(v) = p_{\text{gen}} P_{\text{vocab}}(v) + (1 - p_{\text{gen}}) \sum_{j: \text{src}[j]=v} P_{\text{copy}}(j)$
- **Duplicate Source Tokens:** Handled via `scatter_add_` over `src_ids` into `[B, 4096]`.
- **Masking:** `src_mask` masks out `BOS=0`, `PAD=2`, and invalid positions before `softmax`.
- **Additional Parameters:** `525,313` (`+1.4%` over `37,499,392` base parameters; total `38,024,705`).
