# NR-080 Final Report: Pointer-Generation Forensic Audit

- **200-Case Category Breakdown (`NR080_CATEGORY_ANALYSIS.json`):** `abstention: 40/40`, `correction: 16/40`, `multi_entity: 1/40`, `immediate_copy: 0/40`, `delayed_recall: 0/40` (`57/200 = 28.5%`).
- **Pointer-Gate Behaviour (`NR080_POINTER_GATE_ANALYSIS.json`):** `mean_p_gen_recall_queries = 0.9685`, `mean_p_gen_abstention_queries = 0.9956`. Without explicit gate supervision, `p_gen` stays near `1.0` and under-utilizes the copy pathway.
- **Unseen Synthetic Identifiers (`NR080_FIRST_TOKEN_ANALYSIS.json`):** `first_token_exact = 10/35 (28.6%)`, `free_gen_exact = 8/35 (22.9%)`.
- **50-Conversation Audit (`NR080_CONVERSATION_FAILURE_ANALYSIS.json`):** `8/50` passed, `42/50` failed due to `p_gen ≈ 0.97` first-token divergence.
- **Constraints:** Diagnostic-only; no training, no checkpoint/dataset modification, no public release.
