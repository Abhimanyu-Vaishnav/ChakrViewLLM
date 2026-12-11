# NR-117.1 Validation Report: Identifier Span & Supervision Integrity

**Final Readiness Verdict:** `READY_FOR_NR118_TRAINING_AUTHORIZATION`  
**No training | Zero optimizer steps | No checkpoint modification**

---

## 1. Identifier Format Inventory (`identifier_format_inventory.json`)
- `prefix_2_digits_4`: `7,352` | `prefix_3_digits_4`: `1,510` | `prefix_5_digits_4`: `90`
- Seven-digit identifiers (e.g. `HZZ-9034222`) and four-digit identifiers (`CR-4821`, `WD-1241`) are both matched by `GENERAL_ID_RE = \b([A-Z]{1,6})-(\d{1,10})\b`.

## 2. Full Dataset & Alignment Re-Audit (`dataset_integrity_report.json`, `token_alignment_audit.json`)
- **Train (`2,000` records):** `2,758` identifier occurrences (`IRRELEVANT: 1,093`, `RELEVANT: 1,165`, `SUPERSEDED: 500`).
- **Validation (`300` records):** `423` identifier occurrences (`IRRELEVANT: 179`, `RELEVANT: 169`, `SUPERSEDED: 75`).
- **Test (`300` records):** `429` identifier occurrences (`IRRELEVANT: 179`, `RELEVANT: 175`, `SUPERSEDED: 75`).
- **Token Alignment Failures:** `0` (`VERIFIED` using exact prefix-encoding `tok.encode(prompt[:m.start()])` -> `tok.encode(prompt[:m.end()])`).

## 3. Leakage, Protected Hash & Regression Tests
- `nr093_overlap = 0`, `nr097_test_overlap = 0` (`VERIFIED`).
- Protected NR-111 checkpoint hash: `df8ac9d196590eb81c1a5188a6b515b0d3604cb9903e3c58b57538cfd0109d6f` (`VERIFIED`).
- Unit & regression suite: **8/8 tests passed (`OK` in `0.880s`)**.
