# NR-076.5 Benchmark Specification

## 1. Dataset Source & Integrity
- **Source:** `reports/nr076_2/NR076_2_CASES.jsonl` (150 cases)
- **Dataset SHA-256:** Recorded in `reports/nr076_5/NR076_5_EVAL_SUMMARY.json`
- **Evaluator:** `experiments/nr076_5/run_nr076_5_evaluation.py`

## 2. Evaluation Modes
Each case is evaluated independently in three modes with a fresh `ConversationManager`:
1. `neural`: Recent prompt context only (no archived summary, no FactStore).
2. `memory`: Archived summary + recent prompt context (no FactStore).
3. `hybrid`: Deterministic FactStore retrieval + neural fallback.

## 3. Scoring & Normalization Rules
- **Conservative Normalization:** Unicode NFKC (`unicodedata.normalize("NFKC", s)`), whitespace collapse, strip trailing punctuation (`.!?,।;:`).
- **Factual Retrieval:** Exact match against `expected_answer` after conservative normalization. No loose substring or keyword matching. In `hybrid` mode, requires `[FactStore]` label.
- **Abstention & Unrelated Queries:**
  - Must not leak any active protected fact value not present in the query.
  - Must explicitly abstain or ask for clarification (checked against actual response text, not just mode label).
  - Must be coherent (non-empty, non-degenerate).
- **Mutation Check:** Pre-query and post-query `mgr.facts` JSON snapshots must be identical.

## 4. Known Limitations
- Pure `neural` and `memory` modes use the NR-072 38M checkpoint without entity-copying SFT, so they score `0/150` under strict exact-match and explicit-abstention criteria.
- `hybrid` mode relies on deterministic `FactStore` for factual retrieval (`105/150`) and falls back to the NR-072 neural model on abstention/unrelated queries, where the base model does not reliably produce explicit abstention phrasing.

## 5. Reproduction Commands
```powershell
.venv_gpu\Scripts\python.exe experiments/nr076_5/run_nr076_5_evaluation.py
```
