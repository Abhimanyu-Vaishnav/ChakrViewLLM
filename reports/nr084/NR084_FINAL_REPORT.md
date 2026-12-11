# NR-084 Final Report: Multi-Turn Conversational Learning Experiment

- **Initialization:** `experiments/nr082/checkpoints/chakr_38m_nr082_best.pt` (`38,024,705` params)
- **Dataset (`data/sft/nr084/`):** `4,000` diverse 2–10 turn `ConversationManager`-aligned records (`3,200` train / `400` val / `400` test), `0` benchmark overlap.
- **Training:** `6` epochs, `1,200` optimizer updates, `train_loss`: `0.5182 -> 0.1315`, `best_val_loss`: `0.1418`.
- **Dual Neural-Only Evaluation (`FactStore` Disabled, `NR084_BENCHMARK_COMPARISON.json`):**
  - **NR-083 100-Conversation Suite:** `15/100` (NR-082) → **`60/100 (60.0%)`** (NR-084)
  - **Locked 200-Case Benchmark:** `115/200 (57.5%)` (NR-082) → **`142/200 (71.0%)`** (NR-084)
- **Decision:** NR-084 achieved a major multi-turn and copy-generalization gain (`15% -> 60%` on unseen multi-turn conversations, `57.5% -> 71.0%` on the locked 200-case benchmark). No GitHub release or Hugging Face publication performed.
