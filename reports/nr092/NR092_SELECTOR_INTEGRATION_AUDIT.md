# NR-092 Checkpoint Selector Integration Audit

1. **Is `select_best_eligible_checkpoint()` called by `train_nr089.py`?**
   - **NO (Standalone Utility).** `experiments/nr089/train_nr089.py` saves every epoch checkpoint (`chakr_38m_nr092_ep{ep}.pt`) and selects `chakr_38m_nr092_best.pt` by `val_loss`, while `experiments/nr092/select_nr092_checkpoint.py` is a post-training standalone selector utility.
2. **Neural-Only Evaluation Path (FactStore Disabled):**
   - **YES** — post-training evaluation uses `ChakrCopyAwareModel.generate_greedy()` with `FactStore` disabled.
3. **Metric Provenance:**
   - `select_best_eligible_checkpoint(candidates)` expects a list of dicts produced by actual post-training evaluation runs; it does not hardcode or read stale JSONs.
4. **Checkpoint Hash & Suite Version Tracking:**
   - **NOT ENFORCED IN `select_nr092_checkpoint.py`** — the utility currently checks `locked_200`, `nr083_100`, `nr086_phrasing`, and `val_loss` without requiring `ckpt_sha256` or `suite_version` keys.
5. **Missing/Failed Evaluation Handling:**
   - **SAFE** — `cand.get(metric, 0)` defaults missing metrics to `0`, which fails all three thresholds (`>=150`, `>=45`, `>=15`).
6. **No Eligible Candidate Behavior:**
   - **SAFE** — returns `None` (refuses to designate a best checkpoint).
7. **Original Epoch Checkpoint Preservation:**
   - **SAFE** — `select_best_eligible_checkpoint()` is read-only and never modifies `chakr_38m_nr092_ep{ep}.pt`.
8. **NR-089 & Historical Artifacts Protected:**
   - **YES** (`run_name="nr092"` isolates all outputs).
9. **Integration Tests (`test_nr092_readiness.py`):**
   - **PASS** — covers both eligible (`epoch 2, 3`) and ineligible (`epoch 1` / all-ineligible `None`) scenarios.
10. **Training Status:** **`TRAINING_NOT_LAUNCHED`** (no `optimizer.step()`, no real-data training).
