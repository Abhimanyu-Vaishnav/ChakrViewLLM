# NR-100 Research Decision

**Status:** `NR100_COMPLETED — EVALUATION_STANDARDIZED | TRAINING_NOT_LAUNCHED`

## Answers to Required Decision Questions

1. **Is NR-097 genuinely better than NR-092?**  
   **Partially.** `nr097_best` is stronger on `abstention` (`15/15` vs `4/15` on NR-093; `45/200` vs `0/200` on NR-097 held-out), `correction` (`129/200` vs `108/200`), and `multi_entity` (`126/200` vs `109/200`), but regressed on `delayed_recall` (`12/200` vs `49/200`) and `immediate_copy` (`129/200` vs `142/200`).
2. **Which categories improved?**  
   `abstention`, `correction`, and `multi_entity`.
3. **Which categories regressed?**  
   `delayed_recall` (`-37`) and `immediate_copy` (`-13`).
4. **Strongest verified capability:**  
   `natural_conv` (`25/25`) and `abstention` (`15/15` on NR-093), plus local `correction`/`multi_entity` (`64.5%` / `63.0%` on NR-097 held-out).
5. **Most serious remaining weakness:**  
   `0/160` exact-match generalization on NR-093 unseen phrasing/multi-turn memory, and `12/200` (`6.0%`) on NR-097 `delayed_recall`.
6. **Is the current architecture sufficient, or is a targeted architecture change justified?**  
   **A targeted architecture/attention change is justified.** Compositional data alone (NR-097) lowered `mean_p_gen` but did not enable pointer attention to generalize across unseen phrasing (`0/160` on NR-093) or survive distractor turns (`12/200` on `delayed_recall`).
7. **What should NR-101 investigate?**  
   Diagnose pointer-attention query/key alignment across distractor turns and unseen phrasing (why `PointerCopyGateHead` fails to attend to the source identifier when phrasing or turn distance changes).
8. **What evidence is still missing before another training experiment?**  
   A verified architectural or supervision fix that demonstrates non-zero pointer attention hit rate on NR-093 unseen phrasing and NR-097 `delayed_recall` distractors.
