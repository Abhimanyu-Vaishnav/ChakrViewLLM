# NR-101 Distractor, Position & Phrasing Sensitivity Report

**Scripts:** `experiments/nr101/distractor_experiments.py`, `experiments/nr101/position_experiments.py`  
**Results:** `reports/nr101/NR101_DISTRACTOR_RESULTS.json`, `reports/nr101/NR101_POSITION_PHRASING_RESULTS.json`

## 1. Distractor-Turn Sensitivity (Experiment A)

| Condition | `nr092_ep3` `ptr_hit` | `nr092_ep3` `mean_first_p_gen` | `nr097_best` `ptr_hit` | `nr097_best` `mean_first_p_gen` |
|---|---:|---:|---:|---:|
| `0_distractors` | `2/4` | `0.5858` | `3/4` | `0.5760` |
| `1_distractor` | `3/4` | `0.5589` | `3/4` | `0.6922` |
| `2_distractors` | `3/4` | `0.7212` | `3/4` | `0.7547` |
| `4_distractors` | `3/4` | `0.8555` | `3/4` | `0.8509` |

As distractors increase from `0` to `4`, `mean_first_p_gen` rises monotonically (`0.5760 -> 0.8509` for `nr097_best`), while `ptr_hit` remains `3/4`.

## 2. Position & Phrasing Sensitivity (Experiments B & C)

- Across `beginning`, `middle`, `end`, `direct`, `casual`, and `indirect`, `first_p_gen` remains `0.959–0.9996`, causing both models to emit abstention templates instead of copying `WD-1241`.
- In `nr097_best`, `corrected` lowers `first_p_gen` to `0.4099` and outputs `"1.41"` (partial suffix copy).
