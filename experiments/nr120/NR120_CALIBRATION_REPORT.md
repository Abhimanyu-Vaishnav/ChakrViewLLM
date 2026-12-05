# NR-120 Calibration Report: Inference-Only Generation Gate Calibration

**Final Verdict:** `NO_SAFE_CALIBRATION_FOUND`  
**No training | Zero optimizer steps | No checkpoint modification**

---

## 1. Calibration Dataset (`calibration_dataset_manifest.json`)
- Source: `data/sft/nr117/validation.jsonl` (`150` `cal_fit` / `150` `cal_val`, `0` overlap with `NR-093` and `NR-097` held-out).

## 2. Sweep Results on `nr097_best` (`cal_fit`)

| Strategy | Setting | `abstention` | `copy_and_other` | `mean_first_p_gen` |
|---|---|---:|---:|---:|
| Baseline | `none` | `14/64` (`21.88%`) | `72/86` (`83.72%`) | `0.9998` |
| Threshold A | `0.50` | `16/64` (`25.00%`) | **`0/86` (`0.00%`)** | `0.9998` |
| Threshold A | `0.70` | `16/64` (`25.00%`) | **`0/86` (`0.00%`)** | `0.9998` |
| Threshold A | `0.90` | `17/64` (`26.56%`) | **`0/86` (`0.00%`)** | `0.9998` |
| Logit Bias B | `-0.50` | `14/64` (`21.88%`) | `72/86` (`83.72%`) | `0.9997` |
| Logit Bias B | `+0.50` | `14/64` (`21.88%`) | `72/86` (`83.72%`) | `0.9999` |

## 3. Conclusion & Next Step
- **Why no safe calibration exists:** `nr097_best` already has `mean_first_p_gen = 0.9998`; thresholding `p_gen` collapses multi-token copying (`72/86 -> 0/86`), while logit bias `±0.5` has zero effect.
- **Smallest Justified Next Experiment:** Use `nr097_best` as the canonical baseline (`441/1000`, `45/200` abstention) and investigate **backbone-level** unknown-information representation rather than inference-only gate tweaks.
