# NR-123 Training Results

**Final Verdict:** `TRAINING_COMPLETED_BUT_GATES_FAILED`  
**Branch:** `exp/cbr-01-conversational-breakthrough`

## 1. Authorized Training Run (`experiments/nr123/training_log.json`)
- **Invocations:** `1` (3 epochs, `375` optimizer steps, `peak_vram_mb = 599.53 MB`, `elapsed_sec = 42.91s`)
- **Losses:** Ep1 `val=2.3389`, Ep2 `val=0.3540`, Ep3 `val=0.1313`.
- **Best Checkpoint:** `checkpoints/nr123/chakr_38m_nr123_best.pt` (`4ba59f5715d56fed59020e085b7011d462ede658763f773cf6f0702c7c7529d7`).
- **Protected Parent (`nr097_best`):** `ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f` (unchanged).

## 2. Canonical Evaluation & Acceptance Gates (`experiments/nr123/canonical_evaluation.json`)

| Suite | Metric | `nr097_best` | `nr123_best` | Gate | Status |
|---|---|---:|---:|---|---|
| NR-093 (200) | Overall | `40/200` | `32/200` | `>= 40` | **FAIL** |
| NR-097 (1000) | Overall | `441/1000` | `101/1000` | `>= 441` | **FAIL** |
| NR-097 (1000) | `immediate_copy` | `129/200` | `60/200` | `>= 125` | **FAIL** |
| NR-097 (1000) | `correction` | `129/200` | `25/200` | `>= 129` | **FAIL** |
| NR-097 (1000) | `multi_entity` | `126/200` | `9/200` | `>= 109` | **FAIL** |
| NR-097 (1000) | `delayed_recall` | `12/200` | `6/200` | `>= 49` | **FAIL** |
| NR-097 (1000) | `abstention` | `45/200` | `1/200` | `>= 45` | **FAIL** |
