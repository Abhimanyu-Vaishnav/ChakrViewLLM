# NR-092 Engine Compatibility & Checkpoint-Selection Audit

1. **Engine Compatibility Findings (`experiments/nr089/train_nr089.py`):**
   - Resolved hardcoded `"nr089"` checkpoint/log filenames by adding `run_name = cfg_d.get("run_name", "nr089")` and setting `"run_name": "nr092"` in `NR092_CONFIG`.
   - Added per-epoch checkpoint saving (`chakr_38m_{run_name}_ep{ep}.pt`) so every epoch candidate is preserved.
2. **Checkpoint-Selection Safeguards (`experiments/nr092/select_nr092_checkpoint.py`):**
   - Guardrails derived from NR-084/NR-087/NR-089: `locked_200 >= 150`, `nr083_100 >= 45`, `nr086_phrasing >= 15`.
   - `select_best_eligible_checkpoint()` selects the eligible candidate with lowest `val_loss` (or returns `None` if none is eligible).
3. **Test Results:**
   - `test_nr092_prep.py`: **PASS**
   - `test_nr092_readiness.py`: **PASS**
   - `verify_nr092_safety.py`: **PASS** (`SHA_MATCH=True`, `CANON=True`, `TV_OVERLAP=0`, `DRY_LOSS=0.1588`)
4. **Canonical & Historical Hashes:** Unchanged (`chakr_38m_nr072_v020.pt` = `805db0c1...`, `vocab_4096/vocab.json` = `db4d6119...`).
5. **Training Status:** **`TRAINING_NOT_LAUNCHED`**
