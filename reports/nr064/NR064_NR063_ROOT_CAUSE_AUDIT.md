# NR-064 — NR-063 DEFECT REPRODUCTION AND ROOT-CAUSE AUDIT

**Mission:** NR-064  
**Date:** 2026-11-30  
**Audited Commit:** `b68c70c` (NR-063)  

---

## 1. SFT Conversation Construction (`experiments/nr063/build_sft_v3.py`)
- **Unrelated Adjacent Turns:** Lines 62–66 joined `partner_seed = s_list[(i + 1) % len(s_list)]` every 3rd item (`i % 3 == 0`), concatenating two unrelated Q&A pairs into one dialogue.
- **Mechanical Follow-ups & Truncation:** Lines 67–76 appended generic follow-up prompts (`"Can you summarize the key point?"`) and truncated `seed['assistant'][:140]` as the response.
- **Root Cause:** Optimizing for multi-turn count rather than genuine conversational continuity.

## 2. Corpus Token Measurement (`experiments/nr063/ingest_corpus_v7_expanded.py`)
- **Approximate Token Counts:** Line 110 used `int(len(norm) / 3.8)` for documents `>= 2000` chars when `tok_count is None`, instead of `len(tokenizer.encode(norm))`.
- **Impact:** Final corpus token counts mixed exact BPE counts with character-ratio estimates.

## 3. Licensing and Provenance (`experiments/nr063/ingest_corpus_v7_expanded.py`)
- **Generic License Assignment:** Lines 148–150 assigned `"CC0-1.0 / CC BY-SA 4.0"` to all inherited `corpus_v7_candidate` documents regardless of their original source.

## 4. SSL and Retrieval Security (`experiments/nr063/ingest_corpus_v7_expanded.py`)
- **Disabled TLS Verification:** Lines 55–57 set `ctx.check_hostname = False` and `ctx.verify_mode = ssl.CERT_NONE`.
- **Remediation:** Production ingestion must use standard `ssl.create_default_context()` with full certificate verification, timeouts, and domain allowlists.

## 5. Benchmark Contamination Firewall (`experiments/nr063/ingest_corpus_v7_expanded.py`)
- **Prefix-Only Screening:** Lines 45 and 106 only checked 40-character prefixes (`txt[:40].lower()`), missing full-text, answer-side, and n-gram overlaps.

## 6. Training Pilot & Tied-Embedding Detection (`experiments/nr063/validate_38m_pipeline_and_pilot.py`)
- **Non-Independent Validation:** Lines 67–90 evaluated `val_loss` on `samples[:8]` drawn from `sft_v3_train.jsonl` (the training split).
- **Missing Causal Shift:** Lines 97–135 passed `logits.view(-1, V)` and `y.view(-1)` directly to `cross_entropy` without shifting `logits[:, :-1, :]` against `y[:, 1:]`.
- **False `tied_embeddings=False`:** Line 31 used `len({p.data_ptr() for p in model.parameters()}) < len(list(model.parameters()))`. Because `nn.Module.parameters()` automatically deduplicates tied parameters, both sets have identical length even when weights are tied.
