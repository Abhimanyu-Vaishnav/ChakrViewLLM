# NR-100 Canonical Neural-Only Evaluation Standard

**Contract Version:** `1.0.0`  
**Machine-Readable Config:** `experiments/nr100/evaluation_contract.json`  
**Evaluator:** `experiments/nr100/evaluate_canonical.py`  
**Scoring Module:** `experiments/nr100/scoring.py`  
**Validation Module:** `experiments/nr100/validate_inputs.py`

---

## 1. Core Guarantees

1. **Neural-Only Deterministic Mode:** `factstore_enabled = false`, `deterministic_retrieval_enabled = false`, `torch.inference_mode()`.
2. **Sequential Checkpoint Execution:** One checkpoint loaded at a time on CUDA (`NVIDIA RTX A1000 6GB Laptop GPU`), with explicit `del model`, `gc.collect()`, and `torch.cuda.empty_cache()` between checkpoints.
3. **Canonical Prompt & Generation Path:**
   - **NR-093:** `ConversationManager(tok).build_prompt_ids(include_summary=False)` (includes BOS `0`).
   - **NR-097:** `[0] + tok.encode(r["serialized_prompt"])` (explicit BOS `0`).
   - **Decoding:** `model.generate_greedy(prompt_ids, max_new_tokens=24, device=device)`.
4. **Separate Metric Types:**
   - `exact_match`: Case-insensitive substring match of `expected` in normalized response.
   - `abstention_keyword`: Keyword match against `abstention_keywords` in `evaluation_contract.json`.
   - `structural_natural_conv`: Non-empty response (`len(raw_response.strip()) >= 2`).
5. **Explicit Statuses:** Every case receives `PASS`, `FAIL`, or `INVALID`. Invalid cases are never silently dropped or counted as failures.
