# NR-089 Final Report: Retention-Aware Conversational Training & Phrasing Generalization

- **Training:** `1` authorized run (`4` max epochs, best checkpoint at Epoch `3`, `best_val_loss = 0.1295`), `6,400` train (`50/50` NR-084 replay + NR-087 phrasing) / `755` val.
- **Evaluation (`FactStore` Disabled, `NR089_COMPARISON.json`):**
  - **Locked 200-Case Benchmark:** `142/200` (NR-084) → `126/200` (NR-087) → **`168/200 (84.0%)`** (NR-089 — new all-time high)
  - **NR-083 100-Conversation Suite:** `60/100` (NR-084) → `33/100` (NR-087) → **`52/100`** (NR-089 — recovered `+19` over NR-087)
  - **NR-086 Phrasing-Invariance Suite:** `7/100` (NR-084) → `33/100` (NR-087) → **`8/100`** (NR-089)
- **Canonical Artifacts:** `chakr_38m_nr072_v020.pt` (`805db0c1...`) and `vocab_4096/vocab.json` (`db4d6119...`) unchanged (`NR089_ARTIFACT_HASHES.json`).
- **Status:** Completed cleanly; no additional training launched; no GitHub release or Hugging Face publication.
