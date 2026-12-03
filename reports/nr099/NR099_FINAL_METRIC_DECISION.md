# NR-099 Final Metric Decision

**Status:** `NR099_DIAGNOSTIC_ONLY — TRAINING_NOT_LAUNCHED`

## Official Canonical Metrics (Preserved)

1. **NR-097 Held-Out 1,000 (`chakr_38m_nr097_best.pt`):** **`441 / 1000` (`44.1%`)** per `experiments/nr097/evaluate_nr097.py` and `reports/nr097/NR097_FINAL_EVALUATION_RESULTS.json`.
2. **NR-093 Challenge 200 (`chakr_38m_nr092_ep3.pt`):** **`29 / 200` (`14.5%`)** per `experiments/nr093/run_nr093_audit.py` and `reports/nr093/NR093_EVALUATION_RESULTS.json`.
3. **NR-098 Forensic Run (`400/1000` held-out, `13/200` NR-093):** Retained as diagnostic-only; its lower numbers are fully explained by omitted BOS `[0]` and stricter `expected` string matching.

## Policy

- All future diagnostic scripts must reuse `model.generate_greedy`, `[0]` BOS prepending / `ConversationManager.build_prompt_ids`, and the canonical category scoring rules.
