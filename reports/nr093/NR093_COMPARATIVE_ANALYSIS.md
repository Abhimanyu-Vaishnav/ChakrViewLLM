# NR-093 Comparative Analysis (NR-089 vs NR-092 Ep3)

- **Overall (`FactStore` Disabled, `NR093_EVALUATION_RESULTS.json`):**
  - `nr089_best`: **`31/200 (15.5%)`** (`natural_conv: 25/25`, `abstention: 5/15`, `unseen_phrasing: 1/35`)
  - `nr092_ep3`: **`29/200 (14.5%)`** (`natural_conv: 25/25`, `abstention: 4/15`)
- **Honest Finding:** Both models scored `0/125` on unseen-prefix (`NX-`, `VLT-`, `MTR-`, `QNT-`) and unseen-noun (`vault key`, `badge`, `secondary key`) recall categories. While NR-092 Ep3 improved on `nr083_100` (`58/100`) and `nr086_phrasing` (`34/100`), zero-shot neural copying on completely novel prefixes/nouns remains unsolved without `FactStore`.
- **Status:** `NR093_DIAGNOSTIC_ONLY — TRAINING_NOT_LAUNCHED`
