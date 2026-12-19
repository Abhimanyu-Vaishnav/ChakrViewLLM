# NR-124 to NR-129 Master Investigation Report

**Final Verdict:** `ROOT_CAUSE_IDENTIFIED`  
**Recommendation:** `PRESERVE_NR097_AND_REDESIGN_SUPERVISION`  
**No training occurred | 0 optimizer steps | All protected checkpoints unchanged**

---

## 1. Six-Stage Summary
- **NR-124 (Checkpoint Forensics):** `frozen_max_abs_diff = 0.0` (`VERIFIED`). Only `layers.10`, `layers.11`, and `copy_head` changed.
- **NR-125 (Training Pipeline Audit):** `train_nr123.py` imported `train_nr102.encode_record`, which assigned `gate_val = 0.0` to EOS `[2]` on copy records, and unfroze `layers.10/11` without representation-preservation constraints.
- **NR-126 (Dataset Forensics):** `2,000` train / `300` val, `0` overlap with `NR-093` and `NR-097` held-out (`VERIFIED`).
- **NR-127 (Failure Attribution):** `nr097_best` (`441/1000`) -> `nr123_best` (`101/1000`, `-340`).
- **NR-128 & NR-129 (Recovery Decision):** Preserve `nr097_best` (`ca2a6702...`) as the strongest validated baseline and redesign supervision before any further backbone adaptation.
