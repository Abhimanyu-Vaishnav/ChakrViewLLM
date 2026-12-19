# NR-102 Leakage Audit

**Manifest:** `data/sft/nr102/dataset_manifest.json`  
**Unit Test:** `experiments/nr102/tests/test_nr102_prep.py::test_dataset_manifest_zero_leakage` (`OK`)

- `nr093_exact_overlap`: `0`
- `nr097_test_exact_overlap`: `0`
- Prefixes (`HZ`, `CR`, `PL`, `WD`, `NX`, `VLT`, `MTR`, `QNT`) and nouns (`vault`, `badge`, `safe`, `permit`) are completely excluded from `data/sft/nr102/`.
