# NR-104 Root-Cause Report: NR-102 Catastrophic Forgetting on NR-097 Held-Out

**Status:** `NR104_PARTIAL — ARCHIVE_OR_DIAGNOSTICS_BLOCKED | TRAINING_NOT_LAUNCHED`

## Confirmed Root Causes

1. **Full-Model Unfrozen Fine-Tuning (`train_nr102.py`):**
   - `AdamW(model.parameters(), lr=2e-5)` updated both `backbone` and `copy_head` across `375` optimizer steps on `2,000` synthetic records, overwriting NR-097's learned representation for `HZ/CR/PL/WD` + `vault/badge/safe/permit`.
2. **Coarse Record-Level Gate Supervision (`encode_record`):**
   - `gate_val = 0.0` was applied to *all* target tokens of `"copy"` records (including EOS `[2]`), with `gate_loss_weight = 0.5`.
3. **Checkpoint Selection Without Regression Gate:**
   - `chakr_38m_nr102_best.pt` was selected solely by lowest NR-102 validation loss (`0.1655` at Epoch 3), without checking NR-097 held-out or NR-084 replay retention.
