# NR-137 to NR-140 Master Forensic Report

**Final Verdict:** `NR097_BASELINE_SHOULD_REMAIN_UNTOUCHED`  
**No training | 0 optimizer steps | All protected checkpoints unchanged**

---

## 1. Comparison: NR-097 vs NR-123 vs NR-136

| Suite | Metric | `nr097_best` | `nr123_best` | `nr136_best` |
|---|---|---:|---:|---:|
| NR-093 (200) | Overall | `40/200` | `32/200` | `40/200` |
| NR-097 (1000) | Overall | **`441/1000`** | `101/1000` | `367/1000` |
| NR-097 (1000) | `immediate_copy` | **`129/200`** | `60/200` | `113/200` |
| NR-097 (1000) | `correction` | **`129/200`** | `25/200` | `115/200` |
| NR-097 (1000) | `multi_entity` | **`126/200`** | `9/200` | `118/200` |
| NR-097 (1000) | `delayed_recall` | `12/200` | `6/200` | `13/200` |
| NR-097 (1000) | `abstention` | **`45/200`** | `1/200` | `8/200` |

## 2. Key Forensic Findings
- **NR-137:** `frozen_max_abs_diff = 0.0` (`VERIFIED`). On `abstention_20`, `mean_first_p_gen` dropped from `0.9999` (`nr097_best`) to `0.9677` (`nr136_best`), causing wrong-ID copying (`45/200 -> 8/200`).
- **NR-140 Decision:** Preserve `nr097_best` (`ca2a6702...`) untouched as the strongest validated baseline.
