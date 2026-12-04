# NR-107 Final Report

**Verdict:** `RECOVERY_PARTIAL`  
**Branch:** `exp/cbr-01-conversational-breakthrough`

## 1. Authorized Training Run (`logs/nr107/NR107_TRAINING_LOG.jsonl`)
- **Runs:** `1` (3 epochs completed, `375` optimizer steps, `peak_vram_mb = 691.65 MB`, `elapsed_sec = 31.76s`)
- **Losses:** Ep1 `val=2.7317` (`gate=0.6754`, `sup=0.007`), Ep2 `val=2.5157` (`gate=0.5298`, `sup=0.0058`), Ep3 `val=2.3431` (`gate=0.4445`, `sup=0.0054`).
- **Best Checkpoint:** `checkpoints/nr107/chakr_38m_nr107_best.pt` (`16bdb2d9d23f1fe52b75964fa5cf6d9ef3e3ffe2e4f5eb7f900eca480d0cb71e`).

## 2. Canonical Evaluation (NR-100 Evaluator, FactStore Disabled)

| Suite | Metric | `nr097_best` | `nr102_best` | `nr105_best` | `nr107_best` |
|---|---|---:|---:|---:|---:|
| NR-093 (200) | Overall | `40/200` | `52/200` | `40/200` | `40/200` |
| NR-093 (200) | `exact_match` | `0/160` | `12/160` | `0/160` | `0/160` |
| NR-093 (200) | `abstention` | `15/15` | `15/15` | `15/15` | `15/15` |
| NR-097 (1000) | Overall | `441/1000` | `130/1000` | `400/1000` | `421/1000` |
| NR-097 (1000) | `correction` | `129/200` | `41/200` | `98/200` | **`141/200`** |
| NR-097 (1000) | `multi_entity` | `126/200` | `29/200` | `132/200` | **`128/200`** |
| NR-097 (1000) | `immediate_copy` | `129/200` | `4/200` | `139/200` | `128/200` |
| NR-097 (1000) | `delayed_recall` | `12/200` | `5/200` | `26/200` | `16/200` |
| NR-097 (1000) | `abstention` | `45/200` | `51/200` | `5/200` | `8/200` |

## 3. Gate Summary
- **Passed:** `correction` (`141/200 >= 120/200`), `multi_entity` (`128/200`), `immediate_copy` (`128/200`), `delayed_recall` (`16/200`), `natural_conv` (`25/25`), `NR-093` (`40/200 >= 40/200`).
- **Failed:** NR-097 `abstention` (`8/200 < 40/200`).
