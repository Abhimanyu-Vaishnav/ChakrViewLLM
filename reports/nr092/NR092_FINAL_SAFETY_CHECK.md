# NR-092 Final Pre-Training Safety Check

1. **NR-089 Parent Checkpoint SHA-256:** **PASS** (`SHA_MATCH=True`, `74332acc4337...` matches `NR092_DATASET_MANIFEST.json`).
2. **Architecture, Parameters & Tokenizer:** **PASS** (`38,024,705` params, `ChakrCopyAwareModel` + `vocab_4096` verified).
3. **Category-Wise Counts (`6,400` train / `755` val):** **PASS**
   - Train: `phrasing_copy: 1661`, `correction: 1054`, `delayed_recall: 1047`, `abstention: 653`, `multi_entity: 620`, `instruction_constraint: 235`, `greeting: 234`, `5turn_retention: 224`, `3turn_retention: 224`, `10turn_retention: 224`, `follow_up: 224`.
   - Val: `phrasing_copy: 165`, `correction: 122`, `delayed_recall: 114`, `multi_entity: 80`, `abstention: 75`, `follow_up: 46`, `5turn_retention: 46`, `3turn_retention: 40`, `instruction_constraint: 39`, `10turn_retention: 28`.
4. **Train-Validation Leakage:** **PASS** (`TV_OVERLAP=0`).
5. **Gate Labels, Attention Targets & Copyable Masks:** **PASS** (`compute_copy_gate_and_attention_loss(..., lambda_gate=0.5, lambda_attn=0.5)` verified).
6. **NR-092 Training Engine:** **CONDITIONAL PASS** — `experiments/nr092/train_nr092.py` does not exist (`TRAIN_NR092=False`); NR-092 reuses `experiments/nr089/train_nr089.py` (`run_training(NR092_CONFIG)`).
7. **Validation Checkpoint-Selection Guardrails:** **CONDITIONAL** — `train_nr089.py` selects best checkpoint by `val_loss` only; separate mandatory-copy/conversational regression guardrails are evaluated post-training rather than per-epoch.
8. **NaN/Inf, Grad Accum, Partial Batches, RNG & Interruption:** **PASS** (verified in `experiments/nr089/train_nr089.py`).
9. **Non-Training Synthetic Forward/Backward Test:** **PASS** (`DRY_LOSS=0.1588`, zero `optimizer.step()`).
10. **Canonical Artifact Hashes:** **PASS** (`CANON=True`, `chakr_38m_nr072_v020.pt` and `vocab_4096/vocab.json` unchanged).
11. **Training Status:** **NOT LAUNCHED**
