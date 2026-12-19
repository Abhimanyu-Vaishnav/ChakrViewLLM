# CHAKRVIEW CURRENT STATE

**Current Phase:** Mission NR-076.6 Completed (Runtime Reliability, Evaluation Integrity & NR-077 Preparation Closure)  
**Status:** PASS — FACTSTORE 8/8, CLI 3-MODE E2E PASS, HYBRID 105/150 (0 leaks, 0 mutations), 30-TURN HYBRID 4/6 / NEURAL 0/6 / MEMORY 0/6; NR-077 CONDITIONALLY READY  
**Hugging Face Repository:** `AbhimanyuVaishnav/chakrview-conversational-alpha` (Commit `12d12f9cfad06373cc6b903156080367375826d3`, **PRIVATE**)  
**Active Release Candidate Checkpoint (Frozen):** `release/v1.0.0-rc1/chakr_1_0_rc1_best.pt` (SHA-256 `cf585ebf9aa70f630516eec9c45e85f127e29ed91d6b6ae6a26d44fd20fcce4e`)  
**Conversational Alpha Checkpoint (`v0.10.0-alpha.1`):** `experiments/cv24h_release/chakr_38m_conversational_sft.pt` (SHA-256 `e4beba3ae20f66eccc2cd06a45582087a059eb9117ed15b8ed9ab8e5500ff106`)  
**Pretrained Foundation Checkpoint (38M, 1 Epoch):** `experiments/stage1_nr058b/chakr_chakrgenesis38m_stage1_final.pt` (SHA-256 `92f2aa7487361ec112f1e40a8760993f167733a1943a32e50078338e77ecfcea`)  
**Staged Model Safetensors:** `artifacts/huggingface/chakrview-conversational-alpha/model.safetensors` (SHA-256 `88c7ecd817648356a3e399872682c20a59bebc02873f7af6ae7e795cf8f66724`)  
**Active Tokenizer:** Canonical Byte-Level BPE 4096 (`data/experiments/vocab_4096`, Vocab SHA-256 `db4d6119feddbcc08d0ca8c580965bfc2b6d9729aed741e83044181307e7218a`)  
**Active Hardware:** Intel Core i9-13900H (14C/20T) | 32GB RAM | NVIDIA RTX A1000 6GB Laptop GPU | CUDA 12.6 | PyTorch 2.14.1+cu126  
**Latest Git State:** Mission NR-076.6 runtime reliability and evaluation closure committed on `exp/cbr-01-conversational-breakthrough`, tracking `origin/exp/cbr-01-conversational-breakthrough`.  

### Core Accomplishments from NR-062:
1. **Corpus V7 Volume Gap & Provenance Audit:** Evaluated clean local text archives across all repository stages. Confirmed unique clean decontaminated pretraining volume reaches **4,723,156 tokens** across **12,972 clean documents**. Refused synthetic text manufacturing to artificially inflate metrics. Mapped the 30.3M token deficit to external CC-BY/CC0 dumps (OpenStax, Wikipedia) for structured batch ingestion in NR-063.
2. **Multi-Turn SFT Quality & Leakage Audit:** Audited `sft_v2_multiturn_10k`. Found that despite flawless token-level masking and 65.22% response supervision, 10,000 dialogues are concentrated into **181 unique dialogue trees** across 61 root user prompts, with 100% tree structure leakage from train to validation. Mapped remediation to injecting 5,000+ distinct seeds from UCIP-14R/17.
3. **11-Track Reasoning Benchmark Expansion:** Created `data/reasoning_curriculum/splits/reasoning_eval_11tracks_heldout.jsonl` covering 11 distinct cognitive faculties with deterministic evaluators.
4. **Expanded Security & Memory Sandboxing:** Multi-layer security filter passed 13/13 tests (100% defense, 0% false positives). Validated memory conflict resolution (user move assertion over stale state) and AST calculation whitelisting.
5. **Architectural Benchmark (38M vs 70M):** Measured on RTX A1000 6GB: 38M runs at 137.5 ms/step (1,045.9 MB peak VRAM, 7,445 tok/s); 70M candidate runs at 239.2 ms/step (1,709.1 MB peak VRAM, 4,280 tok/s). Proved 70M architecture fits entirely within 6GB VRAM with 4.29 GB headroom.
6. **Training Authorization Gate Maintained:** Zero full training runs initiated. Ready for user authorization for Mission NR-063.
