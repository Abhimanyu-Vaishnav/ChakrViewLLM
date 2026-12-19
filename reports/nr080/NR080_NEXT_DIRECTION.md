# NR-080 Next Engineering Direction

- **Selected Direction:** **B — Improve First-Token Copy Induction & Gate Supervision**
- **Smoking-Gun Evidence (`NR080_POINTER_GATE_ANALYSIS.json`):**
  - `mean_p_gen_recall_queries = 0.9685` (the copy gate is only `3.15%` open on recall queries!)
  - `mean_p_gen_abstention_queries = 0.9956`
- **Recommended Intervention (for future authorized experiment):** Add explicit binary cross-entropy gate supervision (`p_gen -> 0` on copyable identifier tokens, `p_gen -> 1` on non-copyable/abstention tokens) + copy-attention supervision on the exact source-token positions.
