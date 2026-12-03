# NR-098 Root Cause & Next-Step Decision

**Status:** `NR098_DIAGNOSTIC_ONLY — TRAINING_NOT_LAUNCHED`

## 1. Root-Cause Findings

1. **Compositional Copy Works Locally, Fails Under Distractors & Abstention:**
   - `chakr_38m_nr097_best.pt` achieves `64.5%` on `correction`, `61.0%` on `multi_entity`, and `50.0%` on `immediate_copy` on unseen prefixes/nouns.
   - However, `delayed_recall` drops to `9.0%` (`18/200`) and `abstention` drops to `15.5%` (`31/200`).
2. **Copy-Gate Activation Improved Without Solving Unseen Phrasing:**
   - `mean_p_gen` on NR-093 dropped from `0.7646` (NR-092 Ep3) to `0.6695` (NR-097 Best), yet NR-093 accuracy stayed flat at `13/200`.

## 2. Decision

- Do **not** launch another training run until:
  1. Delayed-recall distractor supervision and abstention calibration are explicitly strengthened.
  2. Pointer attention over long multi-turn contexts is audited for position decay.
- No checkpoints, datasets, or canonical artifacts were modified during NR-098.
