# NR-077.1 Dataset Audit

- **Sources Audited:** `data/sft/nr072_multiturn/splits/`, `data/sft/ucip20_bind/bind_master_2000.jsonl`, `data/sft/cr_exp01/*.jsonl`
- **Unique Deduplicated Records:** `10,565`
- **Splits (80/10/10 by `family_id`):** `train`: `8,452` | `validation`: `1,056` | `test`: `1,057`
- **Observed Language Distribution:**
  - English (`en`): `60.35%`
  - Hindi (`hi`): `28.78%`
  - Hinglish (`hinglish`): `10.87%` (below 30% target; reported honestly without fabrication)
- **Disjointness:** `0` `family_id` overlap across train/validation/test (`NR077_1_SPLIT_DISJOINTNESS.json`).
- **Response-Only Loss Masking:** `200/200` checked records passed (`EOS=1`, `PAD=2`, prompt tokens `-100`) (`NR077_1_MASKING_AUDIT.json`).
