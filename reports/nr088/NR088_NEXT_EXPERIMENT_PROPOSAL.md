# NR-088 Next Experiment Proposal (Requires Separate Authorization)
- **Primary Intervention:** **Balanced Replay + Phrasing-Invariant Copy-Gate Training (NR-089)**
- **Design:** Mix `50%` NR-084 multi-turn conversational replay (`greeting`, `3/5/10-turn`, `follow_up`, `instruction_constraint`, `multi_entity`, `correction`, `abstention`) + `50%` NR-087 phrasing-invariant paraphrases, initialized from `chakr_38m_nr084_best.pt` with `lr=1e-5` and retention-aware validation selection.
