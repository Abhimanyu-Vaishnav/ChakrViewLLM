# NR-076.5 Benchmark Specification

- **Dataset Source:** `reports/nr076_2/NR076_2_CASES.jsonl` (150 cases)
- **Categories:** `en_fact`, `hi_fact`, `hinglish_fact`, `en_corr`, `hi_corr`, `hinglish_corr`, `multi_entity`, `neg_ambig`, `unrelated`
- **Languages:** `en`, `hi`, `hinglish`
- **Normalization Rules:** Unicode NFKC normalization, whitespace collapse (`\s+` -> single space), trailing punctuation stripping (`.!?,।;:`).
- **Scoring Rules:**
  - Factual retrieval: Exact match after normalization; in `hybrid` mode, requires `[FactStore]` label.
  - Expected abstention / unrelated: Must not leak protected active fact values, must contain explicit abstention/clarification markers, and must be coherent (non-empty, non-degenerate).
- **Mutation Check:** JSON-serialized `mgr.facts` snapshot before and after query must be identical.
- **Reproduction Command:**
  ```powershell
  .venv_gpu\Scripts\python.exe experiments/nr076_5/run_nr076_5_evaluation.py
  ```
