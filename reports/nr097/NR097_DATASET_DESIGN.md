# NR-097 Dataset Design
- **Path:** `data/sft/nr097/` (`train.jsonl`: `8,000`, `validation.jsonl`: `1,000`, `test.jsonl`: `1,000`).
- **Composition:** `30%` (`2,400`) NR-084 conversational replay + `70%` (`5,600`) compositional copy/delayed/correction/multi-entity/abstention.
- **Compositional Generalization:** `test.jsonl` holds out unseen prefixes (`HZ`, `CR`, `PL`, `WD`) and unseen nouns (`vault`, `badge`, `safe`, `permit`), with `0` overlap with NR-093.
- **Status:** `NR097_PREPARATION_ONLY — TRAINING_NOT_LAUNCHED`
