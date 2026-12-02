# NR-090 Next Experiment Proposal (NR-091 — Requires Separate Authorization)
- **Selected Strategy:** **A + B — Category-Aware Balanced Replay + Paraphrase Augmentation**
- **Design:** Initialize from `chakr_38m_nr089_best.pt`, use `25%` NR-084 replay + `75%` diverse paraphrase/slot-randomized data, `lr=2e-5`, `3` epochs, `lambda_gate=0.5`, `lambda_attn=0.5`.
- **Success Criteria:** Retain `>=80%` on locked 200-case benchmark AND lift `phrasing_100` above `33/100`.
