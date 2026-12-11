# NR-098 Checkpoint Comparison: NR-092 Ep3 vs NR-097 Best

**Status:** `NR098_DIAGNOSTIC_ONLY — TRAINING_NOT_LAUNCHED`

## 1. Protected Artifacts & Integrity Hashes

| Artifact | Path | SHA-256 |
|---|---|---|
| NR-097 Best | `checkpoints/nr097/chakr_38m_nr097_best.pt` | `ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f` |
| NR-092 Ep3 | `checkpoints/nr092/chakr_38m_nr092_ep3.pt` | `7aae1ca75e8f0e445d5ab309ec77efe14ca3b2e8f9ee1d7eb5fbefeb814aa763` |
| NR-097 Training Log | `logs/nr097/NR097_TRAINING_LOG.jsonl` | `66db9cda8d6d1a4651018d2b8c1411d9fc32645be4e685cb1736627259708d7f` |

---

## 2. NR-093 Challenge Suite Comparison (`data/sft/nr093/challenge_200.jsonl`)

| Checkpoint | Correct / Total | Mean `p_gen` |
|---|---:|---:|
| `chakr_38m_nr092_ep3.pt` | `13 / 200` | `0.7646` |
| `chakr_38m_nr097_best.pt` | `13 / 200` | `0.6695` |

---

## 3. Gate Calibration Shift

- `chakr_38m_nr097_best.pt` lowered `mean_p_gen` on NR-093 from `0.7646` to `0.6695` (`-0.0951`), indicating stronger copy-gate activation.
- However, exact-match accuracy on NR-093 remained `13 / 200` for both checkpoints, showing that lower `p_gen` alone does not resolve multi-turn/unseen-phrasing pointer alignment.
