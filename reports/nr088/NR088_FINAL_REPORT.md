# NR-088 Final Report: Capability Retention, Forgetting & Training Trade-off Audit

- **Retention (`NR088_CAPABILITY_RETENTION.json`):** `both_passed = 27`, `newly_solved_nr087 = 6`, `regressed_from_nr084 = 33`, `both_failed = 34`.
- **Root Cause (`NR088_ROOT_CAUSE_ANALYSIS.md`):** Missing replay of NR-084 categories (`greeting`, `10turn_retention`, `follow_up`, `instruction_constraint`) in `data/sft/nr087/` caused catastrophic forgetting during NR-087's 2,000 updates.
- **Recommendation (`NR088_NEXT_EXPERIMENT_PROPOSAL.md`):** Balanced `50/50` NR-084 replay + NR-087 paraphrase mixture.
- **Constraints:** Diagnostic-only; no training launched, canonical NR-072 & `vocab_4096` unchanged, no GitHub release or Hugging Face publication.
