# NR-086 Inference Path Comparison
- All three paths (`NR-084 100-conv`, `NR-085 challenge-100`, `NR-085 local-20`) execute identical `ChakrCopyAwareModel.generate_greedy(mgr.build_prompt_ids(include_summary=False), max_new_tokens=24, device=device)` with `FactStore` disabled.
- **Conclusion:** Zero inference-path mismatch; the `1/100` and `0/20` results are genuine model generalization limits, not inference bugs.
