# Experiment 3 Proposal (Requires Separate Authorization)

- **Root Cause:** Identical abstention target repetition (`480` copies) + narrow identifier format (`PREFIX-NNN_NN`) prevented zero-shot generalization to `CV-XXXXX`.
- **Proposed Dataset:** Diverse abstention phrasings (no single string >2% of dataset), `<=10%` abstention, `90%` diverse variable-format identifier copying (2–8 digits, mixed prefixes, alphanumeric).
- **Proposed Config:** `lr=2e-5`, `3 epochs`, `batch_size=2`, `grad_accum=8`, evaluated on the locked 200-case benchmark (`FactStore` disabled).
- **Acceptance Criteria:** Non-zero `immediate_copy` (>20%) without collapsing into unnecessary abstention (`<5%` false abstention).
