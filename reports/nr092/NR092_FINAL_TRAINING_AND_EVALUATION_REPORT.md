# NR-092 Final Training & Evaluation Report

- **Training Run:** Exactly **1** authorized run (`3` epochs, `1,200` optimizer updates, `seed=9292`, `lr=2e-5`, `lambda_gate=0.5`, `lambda_attn=0.5`).
- **Training & Validation Loss (`logs/nr092/NR092_TRAINING_LOG.jsonl`):**
  - Epoch 1: `train_loss=0.1349`, `val_loss=0.1376` (`400` updates)
  - Epoch 2: `train_loss=0.1220`, `val_loss=0.1302` (`800` updates)
  - Epoch 3: `train_loss=0.1148`, `val_loss=0.1291` (`1,200` updates)
- **Independent Multi-Epoch Evaluation (`FactStore` Disabled, `NR092_EVALUATION_RUNNER_RESULTS.json`):**
  - `ep1`: `locked_200=158/200`, `nr083_100=52/100`, `nr086_phrasing=33/100`, `val_loss=0.1376` (**ELIGIBLE**)
  - `ep2`: `locked_200=146/200`, `nr083_100=60/100`, `nr086_phrasing=24/100`, `val_loss=0.1302` (**REJECTED**: `below_min_locked_200`)
  - `ep3`: `locked_200=150/200`, `nr083_100=58/100`, `nr086_phrasing=34/100`, `val_loss=0.1291` (**SELECTED BEST**)
- **Selected Checkpoint:** `checkpoints/nr092/chakr_38m_nr092_ep3.pt` (`SHA-256`: `7aae1ca75e8f0e445d5ab309ec77efe14ca3b2e8f9ee1d7eb5fbefeb814aa763`).
- **Comparison:**
  - `NR-084`: `142/200` locked, `60/100` NR-083, `7/100` phrasing
  - `NR-087`: `126/200` locked, `33/100` NR-083, `33/100` phrasing
  - `NR-089`: `168/200` locked, `52/100` NR-083, `8/100` phrasing
  - `NR-092 (ep3)`: **`150/200` locked, `58/100` NR-083, `34/100` phrasing** (highest phrasing-invariance + strong multi-turn retention).
- **Canonical Artifacts:** `chakr_38m_nr072_v020.pt` and `vocab_4096/vocab.json` unchanged.
