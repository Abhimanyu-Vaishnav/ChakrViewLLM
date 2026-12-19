# NR-095 Dataset Supervision Report
- **Datasets Audited:** `data/sft/nr084/`, `data/sft/nr087/`, `data/sft/nr092/` (`6,400` train, `35%` replay / `65%` phrasing).
- **Finding:** `compute_copy_gate_and_attention_loss()` labels are mathematically consistent, but training prefixes (`CV-`, `REF-`, `AB-`, `KL-`) and nouns (`locker`, `serial`, `ticket`) did not cover `NX-`, `VLT-`, `MTR-`, `QNT-` or `vault key`/`badge`.
- **Status:** `NR095_DIAGNOSTIC_ONLY — TRAINING_NOT_LAUNCHED`
