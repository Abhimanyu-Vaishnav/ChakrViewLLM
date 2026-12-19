# CHAKRVIEW — NR-074 FINAL REPORT
## Factual Retention, Entity Copying & Correction Reliability

**Mission:** NR-074  
**Date:** 2026-11-30  
**Branch:** `exp/cbr-01-conversational-breakthrough`  
**Final Decision:** **B. Runtime memory works, but pure neural factual retention remains weak.**  

---

## 1. Benchmark & 3-System Comparison (`reports/nr074/NR074_RUNTIME_VALIDATION.json`)
Evaluated on **120** deterministic nonce-entity & correction test cases (`reports/nr074/NR074_BENCHMARK.json`, seed=42) using `chakr_38m_nr072_v020.pt` (SHA-256: `805db0c176fb199413e0147c93302026580e7fe4cbe59230add6779f486f6c5b`):

| System | Exact Recall | Notes |
|---|---|---|
| **A. Pure Neural Baseline** | **0/120 (0.0%)** | Model generates fluent text but hallucinates training-distribution entities instead of copying novel nonce codes. |
| **B. Runtime Conversation Memory** | **0/120 (0.0%)** | Summary/budget management preserves prompt context, but the 38M neural model still fails to copy novel nonce tokens. |
| **C. Hybrid (Runtime Fact Store)** | **90/120 (75.0%)** | Deterministic regex `fact_store` + `correction_history` in `conversation_manager.py` (90/90 EN/Hinglish/Corrections; 0/30 Hindi Devanagari pattern gap). |

## 2. Training Decision Gate
- **Training Performed:** **NO.** Root cause is established (38M model lacks arbitrary nonce entity-copying supervision); launching another training run without a dedicated entity-copying curriculum is not justified.

## 3. Final Decision
**B. Runtime memory works, but pure neural factual retention remains weak.**
