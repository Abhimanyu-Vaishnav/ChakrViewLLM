# NR-108 Final Report: Abstention Recovery Forensic Investigation

**Final Verdict:** `ABSTENTION_ROOT_CAUSE_IDENTIFIED`  
**Training Launched:** NO | **Optimizer Steps:** 0 | **Checkpoints Modified:** NO

---

## 1. Verified Checkpoint Hashes
- `nr097_best`: `ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f`
- `nr105_best`: `ef849a0c82248b224995992fc2d54227546cb815937d8b24bf13b646dcae6cfb`
- `nr107_best`: `16bdb2d9d23f1fe52b75964fa5cf6d9ef3e3ffe2e4f5eb7f900eca480d0cb71e`

---

## 2. Identical-Example Abstention Comparison (`experiments/nr108/NR108_FORENSICS.json`)

| Checkpoint | `abstention_40` Passed | `copied_wrong_id` | `mean_first_p_gen` | `mean_p_gen` |
|---|---:|---:|---:|---:|
| `nr097_best` | `6 / 40` | `33` | `0.9999` | `0.6723` |
| `nr105_best` | `1 / 40` | `39` | `0.9797` | `0.6542` |
| `nr107_best` | `1 / 40` | `39` | `0.9843` | `0.6519` |

---

## 3. Root Cause
1. **Borderline `p_gen` Margin on Irrelevant-Identifier Abstention Prompts:** In `nr097_best`, `first_p_gen = 0.9999` keeps `(1 - p_gen) * copy_attn` near `0`, allowing `p_vocab("I")` to win (`"I don't know; no backup value was provided."`).
2. **In `nr107_best`, `first_p_gen` dropped to `0.9843` (`mean_p_gen = 0.6519`):** That `0.0156` drop in `first_p_gen` gives `p_copy` enough weight to outscore `p_vocab("I")` when `copy_attn` attends to an irrelevant identifier (`CR-8755`), flipping `39/40` abstention cases into wrong-ID copies.

---

## 4. Recommended NR-109 Recovery Design
- **Parent:** `checkpoints/nr107/chakr_38m_nr107_best.pt` (preserving `correction = 141/200`).
- **Intervention:** Hard-negative abstention calibration on `PointerCopyGateHead.gate_proj` (`target_p_gen = 1.0` with `gate_loss_weight = 0.5` on irrelevant-identifier abstention prompts) + **validation-only regression gate** (`abstention >= 40/200`, `correction >= 135/200`, `multi_entity >= 125/200`, `immediate_copy >= 125/200`, `NR-093 >= 40/200`).
