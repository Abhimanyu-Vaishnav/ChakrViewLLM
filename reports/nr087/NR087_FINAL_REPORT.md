# NR-087 Final Report: Phrasing-Invariant Learning & Slot-Randomization Experiment

- **Initialization:** `experiments/nr084/checkpoints/chakr_38m_nr084_best.pt` (`38,024,705` params)
- **Dataset (`data/sft/nr087/`):** `10,000` paraphrase + slot-randomized records (`8,000` train / `1,000` val / `1,000` test), `0` benchmark overlap.
- **Training:** `4` epochs, `2,000` optimizer updates, `train_loss`: `0.4163 -> 0.1024`, `best_val_loss`: **`0.1011`** (at Epoch 3).
- **Neural-Only Evaluation (`FactStore` Disabled, `NR087_BENCHMARK_COMPARISON.json`):**
  - **NR-086 Phrasing-Invariance Suite:** `7/100` (NR-084) → **`33/100 (33.0%)`** (NR-087)
  - **NR-083 100-Conversation Suite:** `60/100` (NR-084) → `33/100` (NR-087)
  - **Locked 200-Case Benchmark:** `142/200` (NR-084) → `126/200 (63.0%)` (NR-087)
- **Conclusion:** Phrasing-invariance jumped `+26%` (`7/100 -> 33/100`), while some NR-084-specific patterns regressed (`60/100 -> 33/100`, `142/200 -> 126/200`), indicating a classic replay/mixture trade-off.
- **Constraints:** No additional training launched, canonical NR-072 & `vocab_4096` unchanged, no GitHub release or Hugging Face publication.
