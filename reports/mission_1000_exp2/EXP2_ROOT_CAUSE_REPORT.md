# Experiment 2 Root-Cause Report: Abstention Collapse & Recall Failure

1. **Why Benchmark Improved 9% -> 20%:** All `40/40` (`100%`) `abstention` cases passed (up from `18/40` in Exp1), while `0/160` recall cases passed.
2. **Why Abstention Passed 40/40:** `480/2,400` (`20%`) of Exp2 training records shared the exact single target `"I don't know; you have not provided a second code."`, driving `abstention` validation loss to `0.0005`.
3. **Why All 160 Recall Cases Failed:** `immediate_copy` validation loss (`0.0663`) was `132x` higher than `abstention` (`0.0005`), and the 38M model memorized `PRJ-`/`SYS-` prefix patterns rather than generalizable zero-shot pointer copying over unseen `CV-XXXXX` 5-digit identifiers.
4. **Is Low Validation Loss Trustworthy?** The loss calculation itself is bug-free (`EOS=1`, `PAD=2`, `logits[:, :-1]` vs `labels[:, 1:]`), but low aggregate `val_loss=0.0096` is dominated by memorized template prefixes and identical abstention targets.
5. **Target Collapse Evidence:** `RAW_ABS = 45/200` (including `5` unnecessary abstentions on recall cases) and `CONVO_UNNEC_ABS = 3/20`.
