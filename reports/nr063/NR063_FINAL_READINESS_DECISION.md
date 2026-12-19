# CHAKRVIEW — NR-063 FINAL READINESS DECISION

**Mission:** NR-063  
**Date:** 2026-11-30  
**Branch:** `exp/cbr-01-conversational-breakthrough`  
**Primary Model:** `ChakrGenesis38M` (37,499,392 parameters)  

---

## 1. Evidence-Based Readiness Table

| Category | Required Conclusion | Evidence Reference |
|---|---|---|
| **Corpus V7** | **Partial** | 4,919,397 clean tokens (12,991 docs); 30,080,603 token deficit to 35M target (`data/corpus_v7_expanded/corpus_v7_expanded_manifest.json`). |
| **Source licensing** | **Verified** | All 12,991 docs tracked in `data/corpus_v7_expanded/source_manifest.jsonl` (CC0-1.0, PSF-2.0, CC BY-SA 4.0). |
| **Corpus deduplication** | **Passed** | Exact SHA-256 deduplication applied across all splits. |
| **Corpus contamination** | **Passed** | Screened against 359 benchmark fingerprints (`benchmark_v2`, `benchmark_v3`, `fresh_heldout_50`, `reasoning_eval_11tracks`). |
| **SFT V3 diversity** | **Passed** | 7,297 unique UCIP seeds -> 7,297 independent dialogue families (25,806 total turns, avg ~3.53 turns/dialogue). |
| **SFT split independence** | **Passed** | 0 family overlap, 0 exact hash overlap, 0 root prompt overlap across Train (6,569), Val (364), Test (364) (`data/sft/sft_v3_reconstructed/sft_v3_manifest.json`). |
| **Token Contract V2** | **Passed** | 6/6 unit tests passed; 100% EOS (ID 1) supervision and PAD (ID 2) `-100` masking verified. |
| **Reasoning evaluation** | **Valid** | 42 independent items across 14 tracks (`data/reasoning_curriculum/nr063/eval_14tracks_independent.jsonl`); Pure Neural=9.52%, Tool-Assisted=16.67%. |
| **Model compatibility** | **Passed** | Strict `state_dict` load on `chakr_chakrgenesis38m_stage1_final.pt` & `chakr_38m_conversational_sft.pt` (37,499,392 params). |
| **Training pipeline** | **Passed** | 20-step SFT V3 pilot completed: `val_loss` 6.4148 -> 2.2450, checkpoint save/reload/resume at step 10 verified (`reports/nr063/pilot_38m_results.json`). |
| **Hardware feasibility** | **Measured** | RTX A1000 6GB: BS=4, L=512 uses 2,102.7 MB VRAM at 9,344.7 tok/s (`reports/nr063/hardware_benchmark_38m.json`). |
| **Security** | **Improved** | 15/15 regression tests passed (prompt injection, delimiter spoofing, path traversal, secret leakage, unsafe code, benign). |
| **Memory** | **Validated** | Working/Episodic/Long-term separation + conflict resolution ("Mumbai -> Bengaluru") verified. |
| **Self-correction** | **Tool-assisted** | Deterministic AST calculator sandbox verified; not claimed as pure neural self-correction. |
| **Diagnostic pilot** | **Passed** | 20-step bounded pilot passed all finite-gradient, resume, and validation checks. |

---

## 2. Final Training Gate Assessment

1. **Is the corpus sufficiently clean and traceable?** Yes, 100% traceable in `source_manifest.jsonl`, though volume is 4.92M/35M tokens.
2. **Is the SFT V3 dataset genuinely diverse?** Yes, 7,297 unique source families across EN, HI, Hinglish, and SA.
3. **Are train, validation and test independent?** Yes, 0% overlap across all splits.
4. **Is EOS/PAD supervision correct?** Yes, verified in both unit tests and the 20-step pilot.
5. **Is the 38M checkpoint compatible?** Yes, strict load succeeds.
6. **Does the training pipeline resume correctly?** Yes, verified at step 10 of the 20-step pilot.
7. **Is the hardware configuration measured and sustainable?** Yes, 2.10 GB peak VRAM at BS=4, L=512 on 6GB RTX A1000.
8. **Does the model improve on independent evaluation?** Baseline 38M is 9.52% pure neural on 14 tracks; full training is needed to improve this.
9. **Are neural and tool-assisted results separated?** Yes (9.52% pure neural vs 16.67% tool-assisted).
10. **What remains unresolved before production training?** Bridging the 30.08M token gap to reach 35M clean pretraining tokens via bulk public dump ingestion.

---

## 3. Final Recommendation

**CONDITIONALLY READY**

- **SFT V3, Token Contract V2, 14-track evaluation, and the 38M training pipeline are READY.**
- **Blocker for full pretraining:** Corpus V7 is at 4,919,397 tokens (30.08M deficit to 35M target).
- **Recommended Next Mission (NR-064):** Authorize bulk external dump ingestion (e.g., Wikipedia XML / OpenStax) to reach 35M clean tokens, followed by authorized Stage 1 pretraining + SFT V3 on `ChakrGenesis38M`.
