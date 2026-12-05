# NR-122 Next Experiment Proposal

- **Hypothesis:** Unfreezing the top 2 transformer layers of `ChakrGenesis38M` (with `lr=5e-6`) alongside `copy_head` (`lr=2e-5`) on balanced `KNOWN`/`DISTRACTOR`/`ABSTENTION`/`CORRECTION` pairs will separate `KNOWN` vs `DISTRACTOR` query representations (`cos < 0.70`) while preserving `nr097_best` compositional copy.
- **Guardrails:** `<= 5pp` regression on `correction`, `multi_entity`, and `natural_conv`.
