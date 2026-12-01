# NR-076.7 Phase A: NR-076.6 Evaluator Forensic Audit

## Protocol Mismatch Identified
- **CLI Contract (`chat_cli.py` lines 111–112):**
  1. Calls `mgr.add_turn("user", user_in)` (appending the query to `mgr.turns`).
  2. Calls `answer_with_mode(mode, mgr, model, tokenizer, user_in, temperature, device)`.
- **NR-076.6 Workstream B Defect (`experiments/nr076_6/run_nr076_6_evaluation.py`):**
  - `run_workstream_b()` called `answer_with_mode(mode, mgr, model, tok, q, 0.0, device)` **without** first calling `mgr.add_turn("user", q, extract_facts=False)`.
  - Consequently, in `neural` and `memory` modes, `mgr.build_prompt_ids()` built a prompt ending at `Filler reply 20` rather than the probe query `q`.
- **NR-076.7 Repair:**
  - `experiments/nr076_7/run_nr076_7_diagnostics.py` injects `mgr.add_turn("user", q, extract_facts=False)` once per isolated probe and asserts `sum(1 for t in mgr.turns if t["role"] == "user" and t["text"] == q) == 1`.
