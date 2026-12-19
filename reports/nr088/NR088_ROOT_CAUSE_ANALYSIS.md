# NR-088 Root-Cause Analysis
- **Retention Breakdown (`NR088_CAPABILITY_RETENTION.json`):** `both_passed = 27`, `newly_solved_nr087 = 6`, `regressed_from_nr084 = 33`, `both_failed = 34`.
- **Primary Cause:** **Catastrophic forgetting due to missing replay data.** `data/sft/nr087/` contained `0` `greeting`, `10turn_retention`, `follow_up`, and `instruction_constraint` examples (`NR088_DATASET_BALANCE_AUDIT.json`), displacing NR-084's `60/100` multi-turn capabilities while improving unseen phrasing-invariance (`7/100 -> 33/100`).
