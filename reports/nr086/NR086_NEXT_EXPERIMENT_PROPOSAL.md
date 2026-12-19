# NR-086 Next Experiment Proposal (Requires Separate Authorization)
- **Primary Intervention:** **Phrasing-Invariant Paraphrase & Slot-Randomization Copy-Gate Training (NR-087)**
- **Evidence:** `phrasing_inv = 7/100` on `NR086_PHRASING_DIVERSITY.json`; `0` inference-path mismatch.
- **Proposal:** Train on diverse natural paraphrases (imperative, interrogative, indirect, conversational) with randomized slot nouns and identifier formats, using `compute_copy_gate_and_attention_loss`.
