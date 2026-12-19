# NR-111 Final Training Readiness Review

**Status:** `READY_FOR_TRAINING_APPROVAL`  
**Training launched:** NO | **Optimizer steps:** 0 | **Checkpoint modifications:** NO

---

## 1. NR-110 Artifact Verification (Commit `3701d48`)
- `ExperimentalRelevanceGate(hidden_size=512)`: `1,025` trainable parameters, `all-masked` rows safely yield `0.0` copy probability without `NaN`, and `compute_relevance_loss` logs balanced positive/negative masked BCE.
- `test_nr110_integration.py`: **4/4 tests passed (`OK`)**.
- `data/sft/nr110/`: `2,000` train (`irrelevant_hard_neg: 828`, `relevant_copy_or_vocab: 672`, `correction_with_superseded: 500`), `300` validation, `300` test, `0` leakage against NR-093 and NR-097 held-out.

## 2. Proposed NR-111 Training Configuration (`experiments/nr111/config.json`)
- **Starting Checkpoint:** `checkpoints/nr107/chakr_38m_nr107_best.pt` (`16bdb2d9d23f1fe52b75964fa5cf6d9ef3e3ffe2e4f5eb7f900eca480d0cb71e`)
- **Trainable:** `relevance_gate` (`1,025` params) + `copy_head.gate_proj` | **Frozen:** `backbone`, `copy_head.q_proj`, `copy_head.k_proj`
- **Hyperparameters:** `lr=2e-5`, `relevance_loss_weight=0.25`, `gate_loss_weight=0.25`, `batch_size=4`, `grad_accum_steps=4`, `max_epochs=3`, `seed=11101`
- **Expected GPU Memory:** `< 750 MB` on RTX A1000 6GB.

## 3. Acceptance Targets
- `abstention >= 40/200`, `correction >= 135/200`, `multi_entity >= 125/200`, `immediate_copy >= 125/200`, `NR-093 >= 40/200`.
