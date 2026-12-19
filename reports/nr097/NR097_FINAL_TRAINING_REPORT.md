# NR-097 Final Training & Evaluation Report

- **Training Run:** Exactly **1** authorized run (`3` max epochs, best checkpoint at Epoch `2`, `best_val_loss = 0.1006`), `8,000` train (`30%` replay / `70%` compositional) / `1,000` val.
- **Evaluation (`FactStore` Disabled, `NR097_FINAL_EVALUATION_RESULTS.json`):**
  - **Held-Out 1,000-Record Test (Unseen Prefixes `HZ/CR/PL/WD` & Unseen Nouns `vault/badge/safe/permit`):** **`441/1000 (44.1%)`**
  - **Locked 200-Case Benchmark:** **`151/200 (75.5%)`**
  - **NR-083 100-Conversation Suite:** **`55/100`**
  - **NR-086 Phrasing-Invariance Suite:** **`25/100`**
- **Canonical Artifacts:** `chakr_38m_nr072_v020.pt` and `vocab_4096/vocab.json` unchanged.
