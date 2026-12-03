# NR-096 Root-Cause Decision
- **Decision:** **No deterministic implementation bug found** in `PointerCopyGateHead` or `ChakrCopyAwareModel`.
- **Root Cause:** Learned representation & gate calibration (`p_gen = 0.8918` on unseen prefixes/nouns) rather than index-offset or masking errors.
- **Status:** `NR096_DIAGNOSTIC_ONLY — TRAINING_NOT_LAUNCHED`
