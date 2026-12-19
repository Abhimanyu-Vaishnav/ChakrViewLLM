# NR-130 Root Cause Verification

- **Verdict:** `EOS_SUPERVISION_BUG_CONFIRMED`
- `train_nr123.py` reused `train_nr102.collate_batch`, which assigned `0.0` to EOS `[2]` on every copy record.
