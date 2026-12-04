# NR-104 Recovery Strategy

1. **Freeze `backbone` or Use Differential LR (`backbone: 2e-6`, `copy_head: 2e-5`):** Prevents overwriting NR-097's compositional prefix/noun representations.
2. **Token-Level Gate Masking:** Apply `target_p_gen = 0.0` *only* on identifier tokens, and `target_p_gen = 1.0` on EOS/vocab tokens (never `0.0` on EOS).
3. **50% NR-097 Replay + 50% NR-102 Distractor Recovery:** Directly preserves `immediate_copy`, `correction`, and `multi_entity` while training `delayed_recall`.
4. **Regression-Gated Checkpoint Selection:** Reject any epoch that drops `> 5pp` on NR-097 `correction` or `multi_entity`.
