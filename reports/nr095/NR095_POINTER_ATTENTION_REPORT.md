# NR-095 Pointer Attention Report
- **Pointer First-Token Hit Rate (`argmax(copy_attn)` == expected first identifier token):**
  - `nr089_best`: **`1/125 (0.8%)`**
  - `nr092_ep3`: **`1/125 (0.8%)`**
- **Finding:** Even before gate mixing, `copy_attn` itself fails to attend to the unseen identifier's first token in `124/125` cases.
- **Status:** `NR095_DIAGNOSTIC_ONLY — TRAINING_NOT_LAUNCHED`
