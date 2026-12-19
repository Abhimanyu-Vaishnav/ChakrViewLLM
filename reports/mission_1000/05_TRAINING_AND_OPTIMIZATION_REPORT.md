# 05 — Training & Optimization Report (CV-0401 to CV-0500)
- **Experiment 1 (`train_exp1.py`):** `ConversationManager`-aligned high-density (`66.67%` targeted copy/abstention) SFT on `data/sft/mission_1000/` (`960` train / `120` val / `120` test), `lr=5e-5`, `6` epochs, `360` optimizer updates, `peak_vram=1,344.94 MB`.
- **Loss:** `train_loss`: `2.1567 -> 0.2632`, `best_val_loss`: `0.8565`, `test_loss`: `0.8135`.
- **Behavioral Probes:** `0/7` on novel nonce-identifier copying.
