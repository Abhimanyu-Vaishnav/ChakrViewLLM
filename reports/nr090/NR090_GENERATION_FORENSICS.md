# NR-090 Generation & Copy-Gate Forensics
- **Mean `p_gen` on NR-086 Phrasing-100 (`NR090_CASE_LEVEL_ANALYSIS.json`):**
  - `nr084`: `0.6751` (`7/100`)
  - `nr087`: `0.7019` (`33/100`)
  - `nr089`: **`0.8533`** (`8/100`)
- **Finding:** On unseen phrasing queries, NR-089's generation gate `p_gen` shifted back toward vocabulary generation (`0.8533`), causing `25` cases that `nr087` solved to fail in `nr089`.
