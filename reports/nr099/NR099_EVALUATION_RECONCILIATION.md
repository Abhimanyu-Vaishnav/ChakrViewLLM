# NR-099 Evaluation Integrity Reconciliation

**Status:** `NR099_DIAGNOSTIC_ONLY — TRAINING_NOT_LAUNCHED`

---

## 1. NR-097 Held-Out 1,000 Reconciliation (`441/1000` vs `400/1000`)

Both `reports/nr097/NR097_FINAL_EVALUATION_RESULTS.json` (`441/1000`, `44.1%`) and `reports/nr098/NR098_AUDIT_SUMMARY.json` (`400/1000`, `40.0%`) evaluated the **exact same checkpoint** (`checkpoints/nr097/chakr_38m_nr097_best.pt`, SHA-256: `ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f`) on the **exact same 1,000-case frozen dataset** (`data/sft/nr097/test.jsonl`) with `FactStore` disabled.

The `-41` discrepancy is caused by **three implementation differences** in `experiments/nr098/run_nr098_audit.py` vs `experiments/nr097/evaluate_nr097.py`:

| Dimension | `evaluate_nr097.py` (Canonical) | `run_nr098_audit.py` (Forensic) | Impact |
|---|---|---|---|
| **BOS Token** | Prepends `[0]` (`[0] + tok.encode(r["serialized_prompt"])`) | Omitted `[0]` (`tokenizer.encode(prompt)`) | `immediate_copy`: `129` -> `100`; `multi_entity`: `126` -> `122`; `delayed_recall`: `12` -> `18` |
| **Generation** | `model.generate_greedy(pids, max_new_tokens=24, device=device)` | Manual token loop (`eos_id=2`) | Minor termination/token differences |
| **Abstention Scoring** | Keyword match (`"don't know"`, `"not sure"`, `"no backup"`, `"not provided"`) | Exact `target_response` substring match | `abstention`: `45` -> `31` |

**Conclusion:** `441 / 1000` (`44.1%`) is the canonical NR-097 held-out score under the project's official evaluation protocol (`evaluate_nr097.py`).

---

## 2. NR-093 Comparison Reconciliation (`29/200` vs `13/200`)

In `experiments/nr093/run_nr093_audit.py`, `chakr_38m_nr092_ep3.pt` (SHA-256: `7aae1ca75e8f0e445d5ab309ec77efe14ca3b2e8f9ee1d7eb5fbefeb814aa763`) scored `29/200`, whereas in `experiments/nr098/run_nr098_audit.py` both `nr092_ep3` and `nr097_best` scored `13/200`.

The `-16` discrepancy is caused by **three implementation differences**:
1. **`natural_conv` (`25` cases, `expected=None`):** `run_nr093_audit.py` scored `len(ans) >= 2` as PASS; `run_nr098_audit.py` checked `if expected and ...`, which scored **all 25 `natural_conv` cases as FAIL (`0/25`)**.
2. **`abstention` (`15` cases, `expected="ABSTAIN"`):** `run_nr093_audit.py` used keyword matching; `run_nr098_audit.py` checked `"abstain" in pred.lower()`.
3. **Prompt Serialization:** `run_nr093_audit.py` used `ConversationManager(tok).build_prompt_ids(include_summary=False)` (including BOS `[0]`); `run_nr098_audit.py` used `"User: ..."` without BOS `[0]`.

---

## 3. Prefix and Noun Statistics Clarification (`NR098_AUDIT_SUMMARY.json`)

In `reports/nr098/NR098_AUDIT_SUMMARY.json`:
- `by_prefix` totals sum to `333 + 321 + 329 + 320 = 1,303` (> `1,000` records).
- **Reason:** `run_nr098_audit.py` checked `if p in expected or p in prompt` for each prefix (`CR`, `HZ`, `PL`, `WD`). Multi-entity and correction records contain multiple identifiers/prefixes in `prompt`, so a single record can be counted in multiple prefix buckets.
- `by_noun` totals sum to `250 + 250 + 250 + 250 = 1,000` (unique records, 250 per noun).

---

## 4. NR-097 Training Log Integrity (`logs/nr097/NR097_TRAINING_LOG.jsonl`)

- **Confirmed:** `NR097_TRAINING_LOG.jsonl` (SHA-256: `66db9cda8d6d1a4651018d2b8c1411d9fc32645be4e685cb1736627259708d7f`) contains **3 completed epoch entries** (Epochs 1, 2, 3) with `val_loss` = `0.1038` (Ep 1), `0.1006` (Ep 2), `0.1006` (Ep 3).
- **Checkpoint Selection:** `chakr_38m_nr097_best.pt` was selected at `best_epoch = 2` (`best_val_loss = 0.1006`) using validation loss only; `test.jsonl` was excluded from training and checkpoint selection.
