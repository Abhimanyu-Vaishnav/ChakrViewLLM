# NR-113 Final Report: Training/Inference Architecture Parity Repair

**Final Verdict:** `INFERENCE_PARITY_RESTORED`  
**Training launched:** NO | **Optimizer steps:** 0 | **Checkpoints modified:** NO | **Protected hashes intact:** YES

---

## 1. Implementation & Parity Verification
- Created `experiments/nr113/relevance_inference.py` (`ChakrRelevanceAwareModel`) loading both `model_state_dict` and `relevance_gate_state_dict` strictly from `checkpoints/nr111/chakr_38m_nr111_best.pt` (`df8ac9d196590eb81c1a5188a6b515b0d3604cb9903e3c58b57538cfd0109d6f`).
- `experiments/nr113/tests/test_nr113_parity.py`: **1/1 passed (`OK`)** on CPU.

## 2. Original vs Repaired Inference Comparison (`NR-111 Best`)

| Suite | Metric | Original (`eval_nr111.py`) | Repaired (`ChakrRelevanceAwareModel`) |
|---|---|---:|---:|
| NR-093 (200) | Overall | `40 / 200` | `40 / 200` |
| NR-097 (1000) | Overall | `412 / 1000` | `412 / 1000` |
| NR-097 (1000) | `correction` | `138 / 200` | `139 / 200` |
| NR-097 (1000) | `multi_entity` | `127 / 200` | `128 / 200` |
| NR-097 (1000) | `immediate_copy` | `128 / 200` | `127 / 200` |
| NR-097 (1000) | `delayed_recall` | `16 / 200` | `15 / 200` |
| NR-097 (1000) | `abstention` | `3 / 200` | `3 / 200` |

## 3. Key Finding & Next Step
- Parity is restored, and `abstention` remains `3/200` because `ExperimentalRelevanceGate` renormalizes `copy_attn` to sum to `1.0`—so `p_gen` (`0.7403`) still controls whether the model copies or abstains.
- **Recommended Next Step:** Calibrate `p_gen` directly on `nr107_best` (without renormalizing `copy_attn` to `1.0` on unknown prompts) using `target_p_gen = 1.0` on irrelevant-identifier abstention prompts.
