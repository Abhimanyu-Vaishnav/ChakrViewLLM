# NR-079 Final Report: Copy-Aware Conversational Model Development

- **Architecture:** `ChakrCopyAwareModel` (`ChakrGenesis38M` + `PointerCopyGateHead`, `38,024,705` params)
- **Training:** `6` epochs, `1,800` updates on `4,800` `ConversationManager`-aligned records (`lr=2e-5`), `train_loss`: `1.1071 -> 0.0288`, `best_val_loss`: `0.0607`.
- **Locked 200-Case Neural-Only Benchmark (`FactStore` Disabled):**
  - `nr072_canonical`: `0/200 (0.0%)`
  - `m1000_exp1_best`: `18/200 (9.0%)`
  - `m1000_exp2_best`: `40/200 (20.0%)`
  - `m1000_exp3_best`: `41/200 (20.5%)`
  - `nr079_best`: **`57/200 (28.5%)`** (`abstention: 40/40`, **`correction: 16/40 (40.0%)`**, `multi_entity: 1/40`)
- **Realistic Conversations (50):** **`8/50`** (`16.0%`) with `FactStore` disabled.
- **Verdict:** **Context-aware copy-capable research prototype** — NR-079 achieved the highest neural-only score to date (`28.5%`, including `40%` on unseen `CV-XXXXX` corrections), but `immediate_copy` and `delayed_recall` remain `0/40` and overall recall (`28.5%`) is not yet ready for public release without `FactStore`.
- **Canonical Artifacts:** Unchanged; nothing pushed or published.
