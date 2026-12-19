# NR-076.6 Benchmark Specification

- **Dataset Source:** `reports/nr076_2/NR076_2_CASES.jsonl` (150 cases)
- **Modes:** `neural` (recent context only), `memory` (archived summary + neural), `hybrid` (FactStore + neural fallback)
- **Leakage Semantics:** Authorized `[FactStore]` retrieval on factual queries is tracked separately from `unauthorized_disclosures`, `superseded_disclosures`, `abstention_failures`, and `query_mutations`.
- **30-Turn Isolation:** Each of the 6 probes runs in a fresh `ConversationManager` initialized from the same 30-turn history.
- **Reproduction Command:**
  ```powershell
  .venv_gpu\Scripts\python.exe experiments/nr076_6/run_nr076_6_evaluation.py
  ```
