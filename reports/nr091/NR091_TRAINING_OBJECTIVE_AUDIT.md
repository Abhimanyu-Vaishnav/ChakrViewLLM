# NR-091 Training Objective Audit
- **Objective:** `lm_loss + 0.5 * gate_loss + 0.5 * attention_loss` (`compute_copy_gate_and_attention_loss`).
- **Finding:** On phrasing-invariance queries, `false_vocab_gen_rate` (`p_gen > 0.5`) was `89%` in NR-089 vs `86%` in NR-087 and `75%` in NR-084 (`NR091_GATE_TOKEN_FORENSICS.json`).
- **Conclusion:** The objective itself is sound, but the `50/50` mixture at `lr=1e-5` caused the `nr084_replay` half to dominate gate calibration on paraphrased queries.
