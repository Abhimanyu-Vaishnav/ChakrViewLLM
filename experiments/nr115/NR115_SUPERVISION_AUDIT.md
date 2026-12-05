# NR-115 Abstention Supervision Audit

**Verdict:** `SUPERVISION_BUG_CONFIRMED`  
**Training launched:** NO | **Optimizer steps:** 0

## 1. Token-Level Supervision Findings (`experiments/nr115/supervision_diagnostics.json`)

| Category | Records | `rel_pos` (`1.0`) | `rel_neg` (`0.0`) | `rel_ignored` (`-1.0`) |
|---|---:|---:|---:|---:|
| `abstention` | 828 | 0 | **0** | 47,617 |
| `correction` | 637 | 2,817 | 2,227 | 41,562 |
| `immediate_copy` | 123 | 556 | 0 | 5,456 |
| `delayed_recall` | 131 | 546 | 0 | 10,944 |
| `multi_entity` | 128 | 611 | 0 | 8,187 |

## 2. Verified Bug
In `experiments/nr111/train_nr111.py::encode_record`, `rel_target` is only set to `0.0` when `rec.get("superseded_id")` is present. All `828` `abstention` records have `superseded_id = None`, so every irrelevant identifier in `abstention` prompts received `rel_target = -1.0` (IGNORED) instead of `0.0`.

## 3. Smallest Justified Correction
Assign `rel_target = 0.0` to all source identifier tokens in `abstention` records (and non-target distractor identifiers in `multi_entity` records).
