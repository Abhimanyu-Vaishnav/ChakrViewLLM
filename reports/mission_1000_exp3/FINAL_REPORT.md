# Mission 1000 Experiment 3 — Final Report

- **Starting Checkpoint:** `chakr_38m_m1000_exp1_best.pt`
- **Dataset:** `4,000` unique `ConversationManager`-aligned records (`3,200` train / `400` val / `400` test), `0` benchmark overlap, diverse abstention phrasings (`<=10%`).
- **Training:** `6` epochs, `1,200` optimizer updates, `train_loss`: `1.6574 -> 0.0617`, `best_val_loss`: `0.1153`.
- **200-Case Locked Neural Benchmark (`FactStore` Disabled):**
  - `nr072_canonical`: `0/200 (0.0%)`
  - `nr077_3_best`: `0/200 (0.0%)`
  - `m1000_exp1_best`: `18/200 (9.0%)` (`abstention: 18/40`)
  - `m1000_exp2_best`: `40/200 (20.0%)` (`abstention: 40/40`)
  - `m1000_exp3_best`: **`41/200 (20.5%)`** (`abstention: 40/40`, `delayed_recall: 1/40`)
- **Verdict:** Abstention is `100%` (`40/40`) and `delayed_recall` achieved its first `1/40` unseen `CV-XXXXX` match, but generalizable neural entity copying (`1/160` recall) remains insufficient for conversational release without `FactStore`.
- **Canonical Artifacts:** Unchanged; no further experiment launched; nothing pushed or published.
