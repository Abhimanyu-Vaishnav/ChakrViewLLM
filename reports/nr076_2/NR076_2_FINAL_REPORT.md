# CHAKRVIEW — NR-076.2 FINAL REPORT
## Benchmark Integrity, Hindi Correction Repair & Runtime Reliability Sprint

**Mission:** NR-076.2  
**Date:** 2026-11-30  
**Branch:** `exp/cbr-01-conversational-breakthrough`  
**Final Decision:** **A — Evaluation, runtime reliability, 30-turn summary, and CLI integration gates pass. NR-077 ready for separate authorization.**  

---

## 1. Benchmark V2 Results (`reports/nr076_2/NR076_2_EVAL_SUMMARY.json`)
Evaluated on **150** deterministic cases (`reports/nr076_2/NR076_2_CASES.jsonl`) using `chakr_38m_nr072_v020.pt` (SHA-256: `805db0c176fb199413e0147c93302026580e7fe4cbe59230add6779f486f6c5b`):

- **Hybrid (`[FactStore]` / `[Neural Fallback]`):** **135/150 (90.0%)**
- **Pure Neural (`[Neural]`):** **0/150 (0.0%)**
- **Memory+Neural (`[Memory+Neural]`):** **0/150 (0.0%)**
- **Query-Induced FactStore Mutations:** **0/150 (0.0%)**
- **30-Turn Multi-Cycle Summary & Strict Token Budget:** **PASS**
- **Real Subprocess CLI Smoke Test (`chat_cli.py --device cpu --mode hybrid`):** **PASS**

## 2. Training & Governance
- **Training Launched:** **NO.** NR-077 remains a separate, unauthorized proposal (`reports/nr076_1/NR077_REVISED_READINESS.md`).
- **Canonical Hashes:** `chakr_38m_nr072_v020.pt` and `vocab_4096` verified unchanged.
