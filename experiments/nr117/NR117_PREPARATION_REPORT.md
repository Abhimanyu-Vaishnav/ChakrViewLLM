# NR-117 Preparation Report: Abstention Supervision Correction

**Verdict:** `READY_FOR_TRAINING_REVIEW`  
**No training performed | Zero optimizer steps | No checkpoint modified | FactStore disabled | Retrieval disabled | Protected hashes verified**

---

## 1. NR-115 Bug Reproduction & Fix
- **Before (NR-115):** `828` `abstention` records had `rel_pos = 0`, `rel_neg = 0`, `rel_ignored = 47,617`.
- **After (`experiments/nr117/prepare_nr117.py`):** `828` `abstention` records now have `rel_pos = 0`, **`rel_neg = 3,584`**, `rel_ignored = 44,033`.
- **Leakage:** `0` exact overlaps against `NR-093` and `NR-097` held-out `test.jsonl`.

## 2. Training Configuration (`experiments/nr117/training_config.json`)
- **Parent:** `checkpoints/nr111/chakr_38m_nr111_best.pt` (`df8ac9d196590eb81c1a5188a6b515b0d3604cb9903e3c58b57538cfd0109d6f`)
- **Trainable:** `relevance_gate` + `copy_head.gate_proj` | **Frozen:** `backbone`, `copy_head.q_proj`, `copy_head.k_proj`
- **Hyperparameters:** `AdamW`, `lr=2e-5`, `grad_clip=1.0`, `relevance_loss_weight=0.25`, `gate_loss_weight=0.25`, `batch_size=4`, `grad_accum_steps=4`, `max_epochs=3`, `seed=11701`
- **Estimated VRAM / Runtime:** `< 350 MB` / `~35s` on RTX A1000 6GB.

## 3. Acceptance Gates (`experiments/nr117/evaluation_gate_spec.json`)
- `abstention >= 40/200`, `correction >= 135/200`, `multi_entity >= 125/200`, `immediate_copy >= 125/200`, `NR-093 >= 40/200`.
