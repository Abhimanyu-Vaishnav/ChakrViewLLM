# Attention & Information Flow Analysis

- **Finding:** Teacher-forced token accuracy on unseen synthetic identifiers reaches `0.2857`–`0.8000` (`NEURAL_COPY_DIAGNOSTICS.json`), whereas free-generation exact match is `0/5`.
- **Interpretation:** Identifier information is present in the context (`build_prompt_ids()`), but the 37.5M model's first-token selection at the `Assistant:` boundary lacks a sharp copy-head induction signal, causing autoregressive divergence.
