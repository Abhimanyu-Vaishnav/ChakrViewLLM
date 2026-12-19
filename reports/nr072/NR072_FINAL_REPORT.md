# CHAKRVIEW — NR-072 FINAL REPORT
## ChakrView Conversational Alpha v0.2.0

**Mission:** NR-072  
**Date:** 2026-11-30  
**Branch:** `exp/cbr-01-conversational-breakthrough`  
**Final Outcome:** **B. LIMITED EXPERIMENTAL ALPHA READY**  

---

## 1. Model & Release Checkpoint
- **Architecture:** `ChakrGenesis38M` — **37,499,392** unique parameters (`d_model=512`, `n_layers=12`, `n_q_heads=8`, `n_kv_heads=4`, `hidden_dim=1408`, `vocab_size=4096`, `max_seq_len=512`, `tied_embeddings=True`).
- **Checkpoint:** `release/chakrview-conversational-alpha-v0.2.0/chakr_38m_nr072_v020.pt` (SHA-256: `805db0c176fb1994...`, recorded in `SHA256_MANIFEST.json`).
- **Context Window:** **512 tokens** native RoPE limit, with `ConversationManager` injecting `archived_summary` into prompts when earlier turns are archived.

## 2. Training Corpus & Schedule
- **Corpus (`data/sft/nr072_multiturn/`):** **7,477** dialogues (**7,297** single-turn UCIP + **180** genuine multi-turn dialogues across English, Hindi, Hinglish).
- **Training:** **800** optimizer steps (`BS=4, L=384`, cosine LR `3e-5 -> 3e-6`, causal shift, `-100` masking) in **141.4s** on RTX A1000 6GB; `val_loss` improved from **1.0670** to **0.5563**.

## 3. Sealed Evaluation Results
- **14-Track Independent Benchmark (42 items):**
  - **Pure Neural:** **8/42 (19.05%)** (up from 14.29% in NR-071 and 9.52% in NR-063)
  - **Tool-Assisted (AST Calculator):** **10/42 (23.81%)** (up from 21.43% in NR-071)
- **Held-Out Multi-Turn Retention (18 unseen dialogues):** **18/18 (100.0%)** across English, Hindi, and Hinglish.

## 4. Remaining Limitations & Outcome
- **Outcome:** **B. LIMITED EXPERIMENTAL ALPHA READY** — measurably stronger multi-turn retention and 14-track accuracy than NR-071, but 38M parameter capacity and 512-token native context remain alpha-level.
- **Distribution:** `chakr_38m_nr072_v020.pt` (~143 MB) exceeds GitHub's 100 MB file limit and is staged locally in `release/chakrview-conversational-alpha-v0.2.0/`. Private HF repository visibility preserved.
