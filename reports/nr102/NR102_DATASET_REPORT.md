# NR-102 Dataset Report

**Dataset Directory:** `data/sft/nr102/`  
**Manifest:** `data/sft/nr102/dataset_manifest.json`  
**Seed:** `10201`

| Split | Records | `copy` | `vocab` | SHA-256 |
|---|---:|---:|---:|---|
| `train.jsonl` | 2,000 | 1,200 | 800 | `6841ffa5b8ed75e7a7a230ff4fa5d3e16b94aeb66ae858165239a0d4858116f3` |
| `validation.jsonl` | 300 | 180 | 120 | `00a9696a2161dc0ff17bbb819ceeea31ee8f0d5c4a2e507a705ffd1de53a7133` |
| `test.jsonl` | 300 | 180 | 120 | `fee276f0be0beeb9995ac59bed005a8baafd8761bc9a3960a7a4041a820473a3` |

- **Category Mix:** `delayed_recall` (30%), `replay_natural_conv` (30%), `immediate_copy` (10%), `correction` (10%), `multi_entity` (10%), `abstention` (10%).
- **Disjoint Vocabulary:** Uses `TRAIN_PREFIXES` (`AX`, `BK`, `DM`, `FN`, `GR`, `KT`, `LP`, `MV`, `PR`, `ST`, `TR`, `ZN`) and `TRAIN_NOUNS` (`token`, `locker`, `passcode`, `credential`, `keycard`, `serial`, `pin`, `access`), strictly disjoint from NR-097 held-out and NR-093.
