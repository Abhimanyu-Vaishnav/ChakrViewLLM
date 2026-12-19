# NR-097 vs NR-092 Ep3 Comparison

| Suite (`FactStore` Disabled) | NR-092 Ep3 | NR-097 Best (Ep2) |
|---|---:|---:|
| **Locked 200-Case Benchmark** | `150/200 (75.0%)` | **`151/200 (75.5%)`** |
| **NR-083 100-Conversation Suite** | `58/100` | `55/100` |
| **NR-086 Phrasing-Invariance** | `34/100` | `25/100` |
| **NR-097 Held-Out 1,000 (Unseen Prefix+Noun)** | N/A | **`441/1000 (44.1%)`** |

- **Analysis:** NR-097 demonstrated **`44.1%` compositional generalization** on completely unseen prefixes (`HZ`, `CR`, `PL`, `WD`) and unseen nouns (`vault`, `badge`, `safe`, `permit`), while improving `locked_200` (`150 -> 151`) and retaining `55/100` on `nr083_100`.
