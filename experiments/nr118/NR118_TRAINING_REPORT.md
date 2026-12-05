# NR-118 Training Report: Controlled Abstention Supervision

**Final Verdict:** `TRAINING_COMPLETED_BUT_GATES_FAILED`  
**Branch:** `exp/cbr-01-conversational-breakthrough`

## 1. Authorized Training Run (`experiments/nr118/training_log.json`)
- **Invocations:** `1` (3 epochs, `375` optimizer steps, `peak_vram_mb = 410.48 MB`, `elapsed_sec = 37.1s`)
- **Losses:** Ep1 `val=2.0405` (`rel_neg=0.5559`), Ep2 `val=1.9989` (`rel_neg=0.3507`), Ep3 `val=1.9750` (`rel_neg=0.2908`).
- **Best Checkpoint:** `checkpoints/nr118/chakr_38m_nr118_best.pt` (`caa746bcf1e043cc90661c3313484f653f81a98adfe9f2c4a7f49fa9de2f451f`).

## 2. Canonical Evaluation (`experiments/nr118/canonical_evaluation.json`)

| Suite | Metric | `nr097_best` | `nr111_repaired` | `nr118_best` | Gate |
|---|---|---:|---:|---:|---|
| NR-093 (200) | Overall | `40/200` | `40/200` | `40/200` | `>= 40` (**PASS**) |
| NR-097 (1000) | Overall | `441/1000` | `412/1000` | `248/1000` | — |
| NR-097 (1000) | `abstention` | `45/200` | `3/200` | `2/200` | `>= 40` (**FAIL**) |
| NR-097 (1000) | `correction` | `129/200` | `139/200` | `80/200` | `>= 135` (**FAIL**) |
| NR-097 (1000) | `multi_entity` | `126/200` | `128/200` | `37/200` | `>= 125` (**FAIL**) |
| NR-097 (1000) | `immediate_copy` | `129/200` | `127/200` | `116/200` | `>= 125` (**FAIL**) |
| NR-097 (1000) | `delayed_recall` | `12/200` | `15/200` | `13/200` | — |
