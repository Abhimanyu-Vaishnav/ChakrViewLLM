# NR-091 Phase A — Final Design Audit
- **Verified Facts:**
  - `regressed = 25` (`nr087` passed, `nr089` failed), `univ_fail = 61` (`NR091_REGRESSED_CASES.json`, `NR091_UNIVERSAL_FAILURES.json`).
  - `false_vocab_gen_rate` (`p_gen > 0.5`) on phrasing-100: `nr084 = 0.75`, `nr087 = 0.86`, `nr089 = 0.89`.
- **Proposed Next Experiment:** `35%` replay / `65%` paraphrase (`NR091_NEXT_EXPERIMENT_PROPOSAL.md`).
- **Training Status:** **NOT LAUNCHED** (awaiting separate explicit user authorization).
- **Canonical Artifacts:** `chakr_38m_nr072_v020.pt` and `vocab_4096/vocab.json` unchanged (`NR091_ARTIFACT_HASHES.json`).
