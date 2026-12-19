# NR-098 Held-Out 1,000 Forensic Analysis

**Status:** `NR098_DIAGNOSTIC_ONLY — TRAINING_NOT_LAUNCHED`  
**Checkpoint:** `checkpoints/nr097/chakr_38m_nr097_best.pt`  
**SHA-256:** `ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f`  
**Dataset:** `data/sft/nr097/test.jsonl` (1,000 frozen held-out records)  
**Audit Script:** `experiments/nr098/run_nr098_audit.py`  
**Failure Artifact:** `reports/nr098/NR098_FAILURE_CASES.json` (600 failed cases)

---

## 1. Overall Held-Out Result

- **Correct:** `400 / 1000` (`40.0%`)
- **Failures:** `600 / 1000` (`60.0%`)

---

## 2. Category-Wise Breakdown

| Category | Correct | Total | Accuracy |
|---|---:|---:|---:|
| `correction` | 129 | 200 | 64.50% |
| `multi_entity` | 122 | 200 | 61.00% |
| `immediate_copy` | 100 | 200 | 50.00% |
| `abstention` | 31 | 200 | 15.50% |
| `delayed_recall` | 18 | 200 | 9.00% |

---

## 3. Unseen Prefix Breakdown (`HZ`, `CR`, `PL`, `WD`)

| Prefix | Correct | Total | Accuracy |
|---|---:|---:|---:|
| `CR` | 195 | 333 | 58.56% |
| `WD` | 160 | 320 | 50.00% |
| `HZ` | 160 | 321 | 49.84% |
| `PL` | 76 | 329 | 23.10% |

---

## 4. Unseen Noun Breakdown (`vault`, `badge`, `safe`, `permit`)

| Noun | Correct | Total | Accuracy |
|---|---:|---:|---:|
| `badge` | 122 | 250 | 48.80% |
| `safe` | 111 | 250 | 44.40% |
| `permit` | 86 | 250 | 34.40% |
| `vault` | 81 | 250 | 32.40% |

---

## 5. Key Observations

1. **Delayed recall (`9.0%`) and abstention (`15.5%`) dominate the failures**, accounting for 351 of the 600 failures.
2. **Prefix `PL` (`23.10%`) lags `CR` (`58.56%`), `WD` (`50.00%`), and `HZ` (`49.84%`)** by more than 26 percentage points.
3. **Nouns `vault` (`32.40%`) and `permit` (`34.40%`)** lag `badge` (`48.80%`) and `safe` (`44.40%`).
