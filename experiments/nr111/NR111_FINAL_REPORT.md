# NR-111 Final Report: Authorized Relevance-Aware Training

**Final Verdict:** `RECOVERY_PARTIAL`  
**Branch:** `exp/cbr-01-conversational-breakthrough`

## 1. Authorized Training Run (`logs/nr111/NR111_TRAINING_LOG.jsonl`)
- **Runs:** `1` (3 epochs, `375` optimizer steps, `peak_vram_mb = 301.86 MB`, `elapsed_sec = 31.33s`)
- **Losses:** Ep1 `val=2.3431` (`gate=0.3575`, `rel_pos=0.6429`, `rel_neg=0.3875`), Ep2 `val=2.1966` (`gate=0.2784`, `rel_pos=0.45`, `rel_neg=0.4977`), Ep3 `val=2.0958` (`gate=0.2317`, `rel_pos=0.3424`, `rel_neg=0.5551`).
- **Best Checkpoint:** `checkpoints/nr111/chakr_38m_nr111_best.pt` (`df8ac9d196590eb81c1a5188a6b515b0d3604cb9903e3c58b57538cfd0109d6f`).

## 2. Canonical Evaluation (NR-100 Evaluator, FactStore Disabled)

| Suite | Metric | `nr097_best` | `nr105_best` | `nr107_best` | `nr111_best` |
|---|---|---:|---:|---:|---:|
| NR-093 (200) | Overall | `40/200` | `40/200` | `40/200` | `40/200` |
| NR-093 (200) | `exact_match` | `0/160` | `0/160` | `0/160` | `0/160` |
| NR-097 (1000) | Overall | `441/1000` | `400/1000` | `421/1000` | `412/1000` |
| NR-097 (1000) | `correction` | `129/200` | `98/200` | `141/200` | **`138/200`** |
| NR-097 (1000) | `multi_entity` | `126/200` | `132/200` | `128/200` | **`127/200`** |
| NR-097 (1000) | `immediate_copy` | `129/200` | `139/200` | `128/200` | **`128/200`** |
| NR-097 (1000) | `delayed_recall` | `12/200` | `26/200` | `16/200` | `16/200` |
| NR-097 (1000) | `abstention` | `45/200` | `5/200` | `8/200` | `3/200` |

## 3. Acceptance Status
- **Passed:** `correction` (`138/200 >= 135/200`), `multi_entity` (`127/200 >= 125/200`), `immediate_copy` (`128/200 >= 125/200`), `NR-093` (`40/200 >= 40/200`).
- **Failed:** NR-097 `abstention` (`3/200 < 40/200`).
