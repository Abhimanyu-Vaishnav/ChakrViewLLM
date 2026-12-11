# NR-100 Cross-Checkpoint Comparison: NR-092 Ep3 vs NR-097 Best

**Status:** `NR100_COMPLETED — EVALUATION_STANDARDIZED | TRAINING_NOT_LAUNCHED`  
**Device:** `cuda` (`NVIDIA RTX A1000 6GB Laptop GPU`)  
**Peak VRAM:** `nr092_ep3 = 612.3 MB`, `nr097_best = 1056.5 MB`  
**Total Runtime:** `272.96s`  
**Invalid Cases:** `0` across all 2,400 evaluations

---

## 1. NR-093 Challenge 200 (`data/sft/nr093/challenge_200.jsonl`)

| Metric / Category | `nr092_ep3` | `nr097_best` | Delta |
|---|---:|---:|---:|
| **Overall** | `29 / 200` (`14.5%`) | `40 / 200` (`20.0%`) | `+11` (`+5.5%`) |
| `natural_conv` (`structural_natural_conv`) | `25 / 25` | `25 / 25` | `0` |
| `abstention` (`abstention_keyword`) | `4 / 15` | `15 / 15` | `+11` |
| `exact_match` (all 6 copy/memory/instruction cats) | `0 / 160` | `0 / 160` | `0` |

---

## 2. NR-097 Held-Out 1,000 (`data/sft/nr097/test.jsonl`)

| Metric / Category | `nr092_ep3` | `nr097_best` | Delta |
|---|---:|---:|---:|
| **Overall** | `408 / 1000` (`40.8%`) | `441 / 1000` (`44.1%`) | `+33` (`+3.3%`) |
| `exact_match` (800 cases) | `408 / 800` (`51.0%`) | `396 / 800` (`49.5%`) | `-12` (`-1.5%`) |
| `abstention` (`abstention_keyword`, 200 cases) | `0 / 200` (`0.0%`) | `45 / 200` (`22.5%`) | `+45` (`+22.5%`) |
| `immediate_copy` | `142 / 200` | `129 / 200` | `-13` |
| `correction` | `108 / 200` | `129 / 200` | `+21` |
| `multi_entity` | `109 / 200` | `126 / 200` | `+17` |
| `delayed_recall` | `49 / 200` | `12 / 200` | `-37` |
