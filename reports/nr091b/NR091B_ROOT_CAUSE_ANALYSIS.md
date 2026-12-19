# NR-091B Root-Cause Analysis
- **Classification:** **MODEL BEHAVIOR / DATASET SUPERVISION GAP** (NOT an implementation bug and NOT an evaluation metric bug).
- **Evidence:**
  - `q_proj`, `k_proj`, `gate_proj` all receive finite gradients (`0.191`, `0.3071`, `0.0425`, `NR091B_LOSS_GRADIENT_AUDIT.json`).
  - `p_gen_mandatory_copy` rose from `0.7824` (`nr084`) / `0.7830` (`nr087`) to `0.9897` (`nr089`) on `"Locker code: ZX-4821."`.
