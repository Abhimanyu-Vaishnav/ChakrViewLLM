# NR-101 Architecture Decision

**Status:** `NR101_COMPLETED — MULTIPLE_CAUSES_IDENTIFIED | TRAINING_NOT_LAUNCHED`

## Decision

**Target `PointerCopyGateHead` gate calibration (`H2`) and distractor-robust copy supervision (`H3`) in NR-102.**

### Rationale
1. `H7` (generation path) is refuted.
2. `H2` (gate calibration) is the single highest-leverage bottleneck: even when `copy_attn` is 100% locked onto `WD-1241` (`identifier_only_src_mask`), `p_gen >= 0.98` blocks copying.
3. Distractor turns (`H3`) and unseen phrasing (`H6`) both manifest through `p_gen` rising toward `1.0`, triggering `nr097_best`'s learned abstention reflex.
