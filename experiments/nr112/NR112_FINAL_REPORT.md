# NR-112 Final Report: Unknown Information & Abstention Forensics

**Final Verdict:** `UNKNOWN_FAILURE_IDENTIFIED`  
**Training launched:** NO | **Optimizer steps:** 0 | **Checkpoints modified:** NO | **Protected hashes intact:** YES

---

## 1. Verified Checkpoint Hashes
- `nr097_best`: `ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f`
- `nr107_best`: `16bdb2d9d23f1fe52b75964fa5cf6d9ef3e3ffe2e4f5eb7f900eca480d0cb71e`
- `nr111_best`: `df8ac9d196590eb81c1a5188a6b515b0d3604cb9903e3c58b57538cfd0109d6f`

---

## 2. Identical-Example Abstention Comparison (`experiments/nr112/NR112_FORENSICS.json`)

| Checkpoint | `abstention_40` Passed | `copied_wrong_id` | `mean_first_p_gen` | `mean_p_gen` |
|---|---:|---:|---:|---:|
| `nr097_best` | `6 / 40` | `33` | `0.9999` | `0.6723` |
| `nr107_best` | `1 / 40` | `39` | `0.9843` | `0.6519` |
| `nr111_best` | `0 / 40` | `40` | `0.7403` | `0.6582` |

---

## 3. Root Cause
1. **Train/Inference Mismatch on `ExperimentalRelevanceGate`:** `train_nr111.py` trained `copy_head.gate_proj` jointly with `ExperimentalRelevanceGate`, but `eval_nr111.py` (`ChakrCopyAwareModel.generate_greedy`) does not run `ExperimentalRelevanceGate` at inference time.
2. **Resulting `p_gen` Collapse (`0.7403`):** Without `ExperimentalRelevanceGate` at inference, `copy_head.gate_proj` outputs `p_gen = 0.7403` on raw `copy_attn`, causing `40/40` wrong-ID copies on abstention prompts.

---

## 4. Recommended NR-113 Design
- Wire `ExperimentalRelevanceGate` into an isolated `ChakrRelevanceCopyModel` inference wrapper (or calibrate `copy_head.gate_proj` directly without an external gate) and enforce `abstention >= 40/200` + `correction >= 135/200` validation gates.
