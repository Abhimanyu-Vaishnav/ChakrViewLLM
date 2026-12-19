# NR-076.6 Dataset Audit for NR-077 Readiness

- **Target Curriculum:** English 40%, Hindi Devanagari 30%, Hinglish 30%; 2,000+ diverse dialogue records covering exact entity copying, delayed recall, multi-entity distinction, Project A vs B, explicit corrections, multiple consecutive corrections, ambiguous questions, negative/unrelated queries, Unicode/underscored identifiers, and context retention after filler turns.
- **Observed Local Datasets (`data/sft/`):**
  - `data/sft/nr072_multiturn/splits/`: `nr072_train.jsonl` (6,713), `nr072_val.jsonl` (382), `nr072_test.jsonl` (382)
  - `data/sft/ucip20_bind/`: `bind_master_2000.jsonl` (2,000), `bind_train_1600.jsonl` (1,600), `bind_val_200.jsonl` (200), `bind_dev_200.jsonl` (200)
  - `data/sft/cr_exp01/`: `train_1000.jsonl` (1,000), `val_100.jsonl` (100), plus 5x100 test splits
- **Gap Identified:** No dedicated `nr077` combined curriculum manifest with verified `family_id` disjointness, 40/30/30 EN/HI/Hinglish balance, and response-only loss masking audit has been assembled yet.
- **Conclusion:** Raw building blocks exist locally, but the dedicated NR-077 dataset manifest and masking/disjointness audit are not yet finalized.
