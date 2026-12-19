# NR-101 Baseline Reproduction

**Status:** `NR101_COMPLETED — MULTIPLE_CAUSES_IDENTIFIED | TRAINING_NOT_LAUNCHED`  
**Evaluator:** `experiments/nr100/evaluate_canonical.py` (commit `e8ee2e1`)

| Suite | Metric | `nr092_ep3` | `nr097_best` |
|---|---|---:|---:|
| NR-093 (200) | Overall | `29 / 200` | `40 / 200` |
| NR-093 (200) | `natural_conv` | `25 / 25` | `25 / 25` |
| NR-093 (200) | `abstention` | `4 / 15` | `15 / 15` |
| NR-093 (200) | `exact_match` | `0 / 160` | `0 / 160` |
| NR-097 (1000) | Overall | `408 / 1000` | `441 / 1000` |
| NR-097 (1000) | `immediate_copy` | `142 / 200` | `129 / 200` |
| NR-097 (1000) | `correction` | `108 / 200` | `129 / 200` |
| NR-097 (1000) | `multi_entity` | `109 / 200` | `126 / 200` |
| NR-097 (1000) | `delayed_recall` | `49 / 200` | `12 / 200` |
| NR-097 (1000) | `abstention` | `0 / 200` | `45 / 200` |

Baseline reproduced 100% identically.
