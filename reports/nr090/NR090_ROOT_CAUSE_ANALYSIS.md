# NR-090 Root-Cause Analysis
- **Confirmed:** NR-089 achieved `168/200 (84.0%)` on the locked benchmark and `52/100` on NR-083, but `phrasing_100` dropped from `33/100` (NR-087) to `8/100` (`nr087_passed_nr089_failed = 25`), accompanied by `mean_p_gen_phrasing = 0.8533`.
- **Strongly Supported Hypothesis:** At `lr=1e-5` with `50%` NR-084 replay, the `nr084_replay` half reinforced template-specific gate opening (`168/200` on `CV-XXXXX` templates) while suppressing gate opening on paraphrased queries (`0.8533`).
