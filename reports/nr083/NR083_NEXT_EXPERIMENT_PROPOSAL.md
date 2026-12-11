# NR-083 Next Experiment Proposal (Requires Separate Authorization)
- **Primary Intervention:** **Multi-turn & Diverse-Phrasing Copy-Gate Training (NR-084)**
- **Evidence:** NR-082 scored `115/200 (57.5%)` on the `CV-XXXXX` benchmark, but `15/100` on unseen `KAV-XXXX`/`SUT-XXXX` phrasings (`badge ID`, `5turn`/`10turn` filler, `instruction_constraint`) even though `100/100` facts were in context.
- **Proposal:** Train on diverse 3–10 turn conversations with varied entity names (`badge ID`, `ticket`, `key`, `Alpha`/`Beta`), varied abstention phrasings, and `compute_copy_gate_and_attention_loss`.
