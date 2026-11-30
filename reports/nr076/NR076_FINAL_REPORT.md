# CHAKRVIEW — NR-076 FINAL REPORT
## Memory Architecture, Fact Retrieval & Benchmark Reproducibility

**Mission:** NR-076  
**Date:** 2026-11-30  
**Branch:** `exp/cbr-01-conversational-breakthrough`  
**Final Decision:** **B. Runtime architecture improved, but important reliability gaps remain.**  

---

## 1. Three Distinct Execution Modes
- **`neural` (`[Neural]`):** Model + recent prompt context only (no `archived_summary`, no `FactStore`).
- **`memory` (`[Memory+Neural]`):** Model + `ConversationManager` `archived_summary` (no `FactStore`).
- **`hybrid` (`[FactStore]` / `[Neural Fallback]`):** Structured `FactStore` when confident; falls back to `Memory+Neural` otherwise.

## 2. 60-Case Adversarial Evaluation (`reports/nr076/NR076_EVAL_MATRIX.json`)
- **Hybrid Fact Retrieval:** **25/40 (62.5%)** (`ADV-2PROJ` 15/15, `ADV-HING` 10/10, `ADV-HICORR` 0/15).
- **Ambiguous & Programming-Code Rejection:** **20/20 (100.0%)** (`ADV-AMBIG` 10/10, `ADV-PROG` 10/10).
- **Pure Neural & Memory+Neural:** **0/40 (0.0%)**.
- **Export/Import & Reset:** **PASS**.

## 3. Final Decision
**B. Runtime architecture improved, but important reliability gaps remain** (Hindi correction extraction gap in `ADV-HICORR` and 0% pure-neural nonce copying). NR-077 training proposal is ready in `reports/nr076/NR077_SFT_TRAINING_READINESS.md`.
