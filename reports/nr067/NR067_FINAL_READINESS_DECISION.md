# CHAKRVIEW — NR-067 FINAL READINESS DECISION

**Mission:** NR-067  
**Date:** 2026-11-30  
**Branch:** `exp/cbr-01-conversational-breakthrough`  
**Primary Model:** `ChakrGenesis38M` (37,499,392 unique parameters)  

---

## 1. Dataset Eligibility & Volume Accounting (Phase 6)

| Dataset | Documents / Dialogues | Exact Tokens | License Status | Training Eligibility |
|---|---:|---:|---|---|
| **Corpus V7.1 (Wikipedia EN/HI subset)** | 19 | 196,241 | `VERIFIED_LICENSE` (CC BY-SA 4.0) | Conditional (requires attribution) |
| **Corpus V7.1 (Inherited local subset)** | 12,968 | 4,818,130 | `LICENSE_REQUIRES_REVIEW` | **No** (quarantined) |
| **Corpus V8 (Wikipedia CC BY-SA 4.0)** | 10 | 151,747 | `LICENSE_REQUIRES_REVIEW` (missing `revid` & `license_url`) | Conditional (pending `revid` repair) |
| **SFT V5** | 7,297 (all 1-turn) | N/A (SFT) | UCIP-14R / UCIP-17 curated | Conditional (single-turn SFT only) |

---

## 2. Training Readiness Gates (Phase 7)

| Gate | Requirement | Status | Evidence |
|---|---|---|---|
| **A** | Canonical integrity | **PASS** | `e4beba3a...`, `92f2aa74...`, `db4d6119...` all match. |
| **B** | Exact token count reproducibility | **PASS** | V7.1 = 5,014,371; V8 = 151,747 (`reports/nr067/NR067_CORPUS_TOKEN_AUDIT.json`). |
| **C** | Source-level provenance | **PARTIAL** | V8 lacks `revid` & `license_url`; V7.1 inherited docs lack per-doc URLs. |
| **D** | License evidence | **PARTIAL** | 12,972 V7.1 docs + 10 V8 docs require review/repair. |
| **E** | Complete train/val/test isolation | **PASS** | 0 pairwise hash/ID/family/root overlap (`reports/nr067/NR067_FULL_SPLIT_LEAKAGE_AUDIT.json`). |
| **F** | Benchmark contamination controls | **PASS** | Screened against protected benchmark sets. |
| **G** | SFT structural correctness | **PASS** | 7,297 records, 0 role errors, 0 empty errors (`reports/nr067/NR067_SFT_V5_STRUCTURAL_AUDIT.json`). |
| **H** | SFT source eligibility | **PASS** | UCIP-14R / UCIP-17 curated sources. |
| **I** | Language/domain reporting | **PASS** | Reported without artificial balancing. |
| **J** | Reproducible manifests | **PASS** | All manifests and fixture tests (`7/7` passed) committed. |
| **K** | Independent evaluation readiness | **PASS** | 14-track independent eval (`42` items) separated from tools. |

---

## 3. Separate Readiness Verdicts

- **Verified-license pretraining:** **NOT READY** (only 196,241 verified tokens without `revid` gaps).
- **Single-turn SFT:** **READY FOR SEPARATE AUTHORIZATION** (7,297 clean, 0-leakage SFT V5 examples).
- **Genuine multi-turn SFT:** **NOT READY** (0 genuine multi-turn dialogues).
- **Full 35M-token pretraining target:** **NOT READY** (5.01M / 35M).

**Production training was NOT started.**
