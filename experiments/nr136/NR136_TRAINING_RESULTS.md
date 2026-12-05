# NR-136 Training Results

**Verdict:** `TRAINING_COMPLETED_BUT_GATES_FAILED`  
**Branch:** `exp/cbr-01-conversational-breakthrough`

## 1. Authorized Training Run (`experiments/nr136/training_log.json`)
- **Invocations:** `1` (3 epochs, `375` optimizer steps, `peak_vram_mb = 599.53 MB`, `elapsed_sec = 32.53s`)
- **Losses:** Ep1 `val=3.7397`, Ep2 `val=3.3811`, Ep3 `val=3.1092`.
- **Best Checkpoint:** `checkpoints/nr136/chakr_38m_nr136_best.pt` (`d14a6d9d29adfd4a0d857d2d2e60e17821b6762cf4561bd2edb70962997d175f`).
- **Protected Parent (`nr097_best`):** `ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f` (unchanged).

## 2. Canonical Evaluation & Regression Gates (`experiments/nr136/canonical_evaluation.json`)

| Suite | Metric | `nr097_best` | `nr136_best` | Gate | Status |
|---|---|---:|---:|---|---|
| NR-093 (200) | Overall | `40/200` | `40/200` | `>= 40` | **PASS** |
| NR-097 (1000) | Overall | `441/1000` | `367/1000` | `>= 441` | **FAIL** |
| NR-097 (1000) | `immediate_copy` | `129/200` | `113/200` | `>= 129` | **FAIL** |
| NR-097 (1000) | `correction` | `129/200` | `115/200` | `>= 129` | **FAIL** |
| NR-097 (1000) | `multi_entity` | `126/200` | `118/200` | `>= 126` | **FAIL** |
| NR-097 (1000) | `delayed_recall` | `12/200` | `13/200` | `>= 49` | **FAIL** |
| NR-097 (1000) | `abstention` | `45/200` | `8/200` | `>= 45` | **FAIL** |
