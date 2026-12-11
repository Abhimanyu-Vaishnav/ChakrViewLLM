# NR-076.7 Phase D: Pytest Failure Forensics

- **Baseline:** `3156 passed, 32 failed, 7 warnings` (recorded in `reports/nr076_5/NR076_5_TEST_RESULTS.json`).
- **NR-076.6 Impact:** `0` regressions introduced by NR-076.6.
- **Classification of all 32 failures:**
  - `3` obsolete test contracts (`test_batch201_210`, `test_batch221_230`, `test_step512_519`).
  - `29` pre-existing defects (`cand01` extraction runner x10, `sft_engine`/`sft` x6, `language_realizer` x4, `language_understanding` x2, `neural_benchmark_harness` x2, `batch351_380` x1, `nr009` x1, `neural_runtime_adapter` x1, `runtime_acceptance_audit` x1, `step46` x1).
- Full machine-readable ledger: `reports/nr076_7/NR076_7_PYTEST_FAILURE_LEDGER.json`.
