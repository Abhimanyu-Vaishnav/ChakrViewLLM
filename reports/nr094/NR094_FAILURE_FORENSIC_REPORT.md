# NR-094 Deep Failure Forensic Report

- **Scope:** All `125` failed recall cases from `data/sft/nr093/challenge_200.jsonl` (`multiturn_memory: 35`, `followup: 25`, `exact_copy: 25`, `correction: 20`, `instruction: 20`).
- **Input & Context Audit:** **`125/125` (`100%`)** of expected identifiers were present in `ConversationManager.build_prompt_ids()` (`0` truncation or tokenization failures).
- **Copy-Gate Behavior (`NR094_CASE_LEVEL_FAILURES.json`):**
  - `nr089_best`: `mean_p_gen = 0.9285`
  - `nr092_ep3`: `mean_p_gen = 0.8115`
- **Root Cause:** **Learned model generalization** — on unseen prefixes (`NX-`, `VLT-`, `MTR-`, `QNT-`) and unseen nouns (`vault key`, `badge`), `p_gen` remained `> 0.81`, causing vocabulary generation to override pointer copying.
- **Status:** `NR094_DIAGNOSTIC_ONLY — TRAINING_NOT_LAUNCHED`
