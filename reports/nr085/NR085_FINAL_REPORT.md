# NR-085 Final Report: Deep Conversational Capability Audit

- **Checkpoint Audited:** `experiments/nr084/checkpoints/chakr_38m_nr084_best.pt` (`FactStore` disabled)
- **Regression (`NR085_REGRESSION_RESULTS.json`):** `60/100` on NR-083 suite (up from `15/100`), `142/200 (71.0%)` on locked 200-case benchmark (up from `115/200`).
- **Unseen Challenge Suite (`NR085_GENERALIZATION_RESULTS.json`):** **`1/100`** (`missing_info: 1`)
- **20 Local Interactive Conversations (`NR085_LOCAL_INTERACTION_RESULTS.json`):** **`0/20`**
- **Honest Conclusion:** NR-084's `60/100` and `142/200` gains are **template-bound**; phrasing-invariant generalization to unseen nouns (`serial`, `locker`, `backup`, `LOC-400`) remains `1/100`.
- **Constraints:** No training launched, canonical NR-072 & `vocab_4096` unchanged, no GitHub release or Hugging Face publication.
