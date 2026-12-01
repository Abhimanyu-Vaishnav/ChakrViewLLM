# NR-087 Source Audit
- **Starting Checkpoint:** `experiments/nr084/checkpoints/chakr_38m_nr084_best.pt` (`60/100` on NR-083, `142/200` on locked benchmark, `7/100` on NR-086 phrasing-invariance).
- **Root Cause:** NR-084 had `unique_question_lines = 1` per category/slot, causing template & prefix memorization.
- **Intervention:** Phrasing-invariant paraphrase + slot-randomization dataset (`8,000` train / `1,000` val / `1,000` test) with `compute_copy_gate_and_attention_loss`.
