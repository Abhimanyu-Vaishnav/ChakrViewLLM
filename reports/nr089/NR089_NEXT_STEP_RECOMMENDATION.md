# NR-089 Next Step Recommendation
- NR-089 achieved **`168/200 (84.0%)`** on the locked 200-case benchmark and recovered **`52/100`** on NR-083, but `phrasing_invariance` (`8/100`) was dominated by the `nr084_replay` half at `lr=1e-5`.
- **Recommendation (NR-090, requires separate authorization):** Use a `30% replay / 70% paraphrase` mixture or higher-weight paraphrase sampling to retain `84%+` copy/multi-turn accuracy while lifting `phrasing_invariance` above `33/100`.
