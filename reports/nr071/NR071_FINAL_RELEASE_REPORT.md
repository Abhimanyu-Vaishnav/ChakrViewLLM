# CHAKRVIEW — NR-071 FINAL RELEASE REPORT
## ChakrView Conversational Alpha v0.1.0

**Mission:** NR-071  
**Date:** 2026-11-30  
**Branch:** `exp/cbr-01-conversational-breakthrough`  
**Release Outcome:** **B. LIMITED EXPERIMENTAL ALPHA READY**  

---

## 1. Release Artifact & Architecture
- **Release Checkpoint:** `release/chakrview-conversational-alpha/chakr_38m_nr071_alpha.pt` (SHA-256: `4d20e8636a71d645...`, recorded in `release/chakrview-conversational-alpha/SHA256_MANIFEST.json`).
- **Architecture:** `ChakrGenesis38M` — **37,499,392** unique parameters (`d_model=512`, `n_layers=12`, `n_q_heads=8`, `n_kv_heads=4`, `hidden_dim=1408`, `vocab_size=4096`, `max_seq_len=512`, `tied_embeddings=True`).

## 2. Training & Data Summary
- **Corpus (`data/sft/nr071_multiturn/`):** **7,303** dialogues (**7,297** clean single-turn UCIP + **6** curated genuine multi-turn dialogues across English, Hindi, Hinglish).
- **Training Run:** **600** optimizer steps (`BS=4, L=256`, cosine LR `5e-5 -> 5e-6`, causal shift, `-100` prompt/PAD masking, `EOS=1` supervision) in **77.9s** on RTX A1000 6GB.
- **Validation Loss:** Improved from **5.0507** (step 0) to **0.5550** (step 600).

## 3. Independent Evaluation & Runtime Performance
- **14-Track Independent Benchmark (42 items):**
  - **Pure Neural:** **6/42 (14.29%)** (vs. 4/42 = 9.52% baseline)
  - **Tool-Assisted (AST Calculator):** **9/42 (21.43%)** (vs. 7/42 = 16.67% baseline)
- **Inference Speed:** **103.3 tokens/sec** on CUDA (`NR071_EVAL_AND_RUNTIME.json`).
- **Context & CLI:** Standalone `chat_cli.py` and `conversation_manager.py` (512-token context window, `/reset`, `/context`, `/export`) verified.

## 4. Known Limitations & Release Decision
- **Outcome:** **B. LIMITED EXPERIMENTAL ALPHA READY** — the model runs reproducibly and supports local CLI/API conversation, but multi-turn training volume (6 dialogues) and 38M factual/reasoning capacity remain limited.
- **Hugging Face:** Private repository visibility preserved; no HF upload or public GitHub release was performed.
