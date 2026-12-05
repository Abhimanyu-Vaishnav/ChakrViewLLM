# NR-125 Training Pipeline Audit

- `train_nr123.py` reused `train_nr102.encode_record`, assigning `gate_val=0.0` to EOS `[2]` on copy records.
- Unfrozen `layers.10/11` drifted representations while `val_loss` dropped to `0.1313`.
