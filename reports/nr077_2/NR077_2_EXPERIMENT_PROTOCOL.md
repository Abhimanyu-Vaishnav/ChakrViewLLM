# NR-077.2 Experiment Protocol & Safety Gates

- **Output Directory:** `experiments/nr077_run/` (isolated; canonical `chakr_38m_nr072_v020.pt` never overwritten)
- **Checkpointing:** Save every `100` steps + best validation loss checkpoint; early stopping patience `2` evals.
- **Safety Checks:** NaN/Inf loss guard, gradient norm clipping (`1.0`), `test.jsonl` held out strictly for final post-training evaluation.
- **Evaluation Gates:** Validation loss reduction, exact copy accuracy > `0/7` baseline, zero regression on abstention/leakage.
