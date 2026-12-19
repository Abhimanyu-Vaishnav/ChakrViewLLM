# NR-123 Next Experiment Proposal

- **Hypothesis:** Unfreezing the top 2 transformer layers of `ChakrGenesis38M` (`lr=5e-6`) alongside `copy_head` (`lr=2e-5`) on balanced `KNOWN`/`DISTRACTOR`/`ABSTENTION`/`CORRECTION` pairs will raise `known_vs_distractor` linear separability from `47.5%` to `> 85%` and improve `abstention` without `> 5pp` regression on `correction`/`multi_entity`.
