# NR-091 Next Experiment Proposal (Requires Separate Authorization)
- **Recommended Strategy:** **35% NR-084 Replay / 65% NR-087 Paraphrase Mixture** (`NR091_SAMPLING_SIMULATION.json`: `2,240` replay + `4,160` paraphrase).
- **Rationale:** `35/65` provides stronger paraphrase/slot-randomization pressure than `50/50` (which regressed phrasing to `8/100`) while retaining enough `nr084_replay` (`2,240` records) to prevent the catastrophic forgetting seen in `0/100` replay (`NR-087`).
- **Config:** Init from `chakr_38m_nr089_best.pt`, `lr=2e-5`, `3` epochs, `lambda_gate=0.5`, `lambda_attn=0.5`.
- **Success Criteria:** Locked 200-case `>= 160/200 (80%)`, NR-083 `>= 50/100`, NR-086 phrasing `>= 35/100`.
