# MISSION NR-059: CONVERSATIONAL FAILURE ANALYSIS & ROOT-CAUSE INVESTIGATION

**Mission Reference:** NR-059  
**Date:** 30 November 2026  
**Target Checkpoint:** `experiments/cv24h_release/chakr_38m_conversational_sft.pt` (SHA-256: `e4beba3ae20f66eccc2cd06a45582087a059eb9117ed15b8ed9ab8e5500ff106`)  
**Base Checkpoint:** `experiments/stage1_nr058b/chakr_chakrgenesis38m_stage1_final.pt` (SHA-256: `92f2aa7487361ec112f1e40a8760993f167733a1943a32e50078338e77ecfcea`)  
**Canonical Vocabulary:** `data/experiments/vocab_4096/vocab.json` (SHA-256: `db4d6119feddbcc08d0ca8c580965bfc2b6d9729aed741e83044181307e7218a`)  
**Remote Private Hugging Face Package:** `AbhimanyuVaishnav/chakrview-conversational-alpha` (Commit `12d12f9c`, Private)  
**Workspace:** `D:\Project\ChakrView`  
**Investigation Status:** **COMPLETED WITH DEFINITIVE EVIDENCE**

---

## 1. Executive Summary

Mission **NR-059** was executed to determine with mathematical and empirical rigor why **ChakrGenesis38M Conversational Alpha (`v0.10.0-alpha.1`)** exhibits semantic drift, factual hallucination, instruction failures, and repetition.

### Core Discoveries:
1. **The Primary Bottleneck is Severe Pretraining & SFT Data Undertraining (CONFIRMED):**  
   The 38M parameter model was pretrained on only 1 epoch of Corpus V6 (~4.17M active tokens, or 0.11 tokens/param) and fine-tuned on only 1,451 dialogues containing 63,334 supervised response tokens (~1.7 tokens/param). In comparison, standard scaling laws (Chinchilla) prescribe 20 tokens/param (~750M tokens) for a 38M model. The model has only seen ~0.55% of the data volume required to internalize factual knowledge, syntactic grounding, or instruction semantics.
2. **Deterministic CPU vs. GPU Equivalence Confirmed (CONFIRMED):**  
   CPU (FP32) and GPU (FP32) logits are numerically identical (Cosine Similarity = `1.000000`, Max Absolute Error = `0.000006`). Under deterministic greedy decoding, CPU and GPU produce **100% identical token-for-token outputs**. Apparent differences in conversational samples stemmed exclusively from:
   - GPU FP16 autocast introducing tiny rounding noise (`Max Err ~ 0.0039`), and
   - Stochastic multinomial sampling amplifying tiny logit permutations when `temperature > 0`.
3. **Severe Repetition Under Greedy Decoding Driven by Learned Token Loops (CONFIRMED):**  
   Under greedy decoding (`temperature=0.0, rep_penalty=1.0`), **39.2% of prompts collapse into infinite n-gram loops** (e.g., Hindi: `"है कि है कि है कि"`). Repetition penalty (`1.15`–`1.30`) suppresses exact loops, but forces the model into tangential semantic drift because the underlying probability distribution has low entropy outside repetitive phrases.
4. **Prompt Format Fragility (CONFIRMED):**  
   The model was strictly trained on the rigid template `"User: ...\nAssistant: ... <turn_end>"`. Micro-experiments prove that omitting role labels causes empty generation or prompt continuation, and alternative formats (e.g., `"Q: ...\nA:"`) degrade semantic relevance by 100%.
5. **Loss Masking is Correctly Implemented but Data-Starved (CONFIRMED):**  
   Gradient backpropagation micro-experiments confirm that `ignore_index=-100` correctly zeroes out loss and gradient contributions from prompt positions. However, 63.4% of tensor positions in the SFT batches were zero-padded, leaving only 63,334 active supervised tokens across 3 epochs.

---

## 2. Environment, Hardware & Artifact Verification

- **Operating System:** Windows 11 (64-bit)
- **Host CPU:** Intel Core i9-13900H (14 cores, 20 threads)
- **Host GPU:** NVIDIA RTX A1000 6GB Laptop GPU (Driver: 572.70, CUDA 12.8 / PyTorch CUDA 12.6)
- **Software Environments:**
  - Audit CPU Environment: `.venv_hf_audit` (Python 3.14.0, PyTorch 2.15.0+cpu, safetensors 0.5.3)
  - Production GPU Environment: `.venv_gpu` (Python 3.11.9, PyTorch 2.14.1+cu126, CUDA 12.6)
- **Artifact Hashes:**
  - Conversational Checkpoint: `e4beba3ae20f66eccc2cd06a45582087a059eb9117ed15b8ed9ab8e5500ff106` (**MATCH**)
  - Pretrained Base Checkpoint: `92f2aa7487361ec112f1e40a8760993f167733a1943a32e50078338e77ecfcea` (**MATCH**)
  - Model Safetensors: `88c7ecd817648356a3e399872682c20a59bebc02873f7af6ae7e795cf8f66724` (**MATCH**)
  - Tokenizer Vocabulary (4096 BPE): `db4d6119feddbcc08d0ca8c580965bfc2b6d9729aed741e83044181307e7218a` (**MATCH**)
  - Tokenizer Merges: `ada4b1dcfbb3d962a2e60203089881872a5063de73b2fef9eeff81ce0016efa7` (**MATCH**)

---

## 3. Comprehensive 120-Prompt Generation Baseline

A benchmark of 120 fixed prompts across 12 distinct categories (10 prompts each) was authored and executed across multiple decoding modes:

### Benchmark Execution Summary
- **Greedy CPU (`temp=0.0, rep_pen=1.0`):** 120 prompts executed in 111.97s (0.933s / prompt).
- **Greedy GPU (`temp=0.0, rep_pen=1.0`):** 120 prompts executed in 78.06s (0.651s / prompt).
- **Sampling GPU (`temp=0.7, top_k=40, top_p=0.9, rep_pen=1.15`):** 120 prompts executed in 100.26s (0.835s / prompt).

### Failure Distribution Across 120 Prompts

| Failure Mode | Greedy Decoding (CPU) Count (%) | Sampling Decoding (CUDA) Count (%) | Classification Definition |
| :--- | :---: | :---: | :--- |
| **Endless Generation** | 56 (46.7%) | 46 (38.3%) | Exhausts `max_new_tokens` without emitting EOS/delimiter token `2` |
| **Repetition Loops** | 47 (39.2%) | 2 (1.7%) | Generates repeating n-grams (3+ times in sequence) |
| **Factual Error** | 28 (23.3%) | 30 (25.0%) | Fails exact ground-truth science, math, or geography facts |
| **Context Loss** | 10 (8.3%) | 10 (8.3%) | Incapable of retrieving facts stated in previous dialogue turns |
| **Semantic Irrelevance** | 10 (8.3%) | 10 (8.3%) | Responds with grammatically formed text unrelated to reading passage |
| **Instruction Failure** | 10 (8.3%) | 10 (8.3%) | Violates explicit constraints (e.g., "say only YES", capitalization, counting) |
| **Hallucination** | 5 (4.2%) | 10 (8.3%) | Fabricates non-existent entities or associations |
| **Premature Termination** | 5 (4.2%) | 6 (5.0%) | Generates $\le 2$ tokens before emitting turn-end delimiter |
| **Partially Coherent** | 21 (17.5%) | 20 (16.7%) | Grammatically plausible conversational responses (mostly greetings/identities) |

---

## 4. Root-Cause Investigation & Finding Labels

### 4.1 Root Cause 1: Severe Pretraining & SFT Data Undertraining
- **Label:** **CONFIRMED**
- **Evidence:**
  - Model Parameters: 37,499,392.
  - Pretraining Exposure: 4,170,667 tokens across 1,305 steps. Token-to-parameter ratio = **0.11:1**.
  - SFT Exposure: 1,451 dialogues $\times$ 43.6 response tokens = **63,334 supervised tokens** across 273 steps.
  - Contrast with Established Theory: Chinchilla optimal pretraining requires $\sim 20$ tokens per parameter (750M tokens). Llama-3 and Gemma utilize $> 1,000$ tokens per parameter.
  - SFT datasets in production (e.g., UltraChat, OpenHermes) contain $10^5$ to $10^6$ dialogues, not $1.4 \times 10^3$.
  - Consequently, the model has learned basic subword byte transitions and surface grammar, but possesses almost no embedded world knowledge or reasoning weights.

### 4.2 Root Cause 2: Overloaded Delimiter (Token ID 2) & Ending Ambiguity
- **Label:** **CONFIRMED**
- **Evidence:**
  - Token ID `2` was overloaded during pretraining/SFT to serve both as padding (`-100` target mask) and as utterance delimiter (`[2]`).
  - In 46.7% of greedy prompts, the model fails to predict Token ID `2` before hitting `max_new_tokens` (48 tokens). Because the model was trained on long multi-turn responses without intermediate step supervision, its probability of emitting Token ID `2` remains low until 40–60 tokens have been produced.

### 4.3 Root Cause 3: Degenerate Attractor Loops in Greedy Decoding
- **Label:** **CONFIRMED**
- **Evidence:**
  - In Greedy mode, Hindi prompts produce 100% repetition loops (`"है कि है कि रेखांकित करता है कि प्रस्तुत वाक्य स्पष्ट करता है कि"`).
  - English prompts produce self-reinforcing loops (`"the provided distance of the provided distance..."`).
  - Decoding sweep shows:
    - At `repetition_penalty = 1.0`: Model falls into attractor cycles within 10 tokens.
    - At `repetition_penalty = 1.15`: Model avoids immediate token repeats, but jumps into adjacent, semantically drifted vocab tokens.
    - At `repetition_penalty >= 1.5`: Model produces severely disjointed tokens due to over-penalization of common function words (`and`, `the`, `is`, `ki`, `ko`).

### 4.4 Root Cause 4: CPU vs. GPU Logit Parity & Autocast Sampling Variance
- **Label:** **CONFIRMED**
- **Evidence:**
  - On identical prompt `"User: Hello! Who are you?\nAssistant:"`:
    - CPU (FP32) vs GPU (FP32): Cosine Similarity = `1.000000`, Max Absolute Error = `0.000006`.
    - First Token: Token ID `35` (`' '`) on both devices.
    - 32-Token Greedy Output: Identical string on CPU and GPU (`" I am ChakrView, an indigenous neural language model environment to assist you today?"`).
  - GPU FP16 autocast introduces a small numerical perturbation (`Max Err = 0.003941`). When sampling is enabled (`temperature=0.7`), this tiny shift causes different branch selections in `torch.multinomial`, leading to completely divergent sampled paths.
  - Conclusion: There is **no GPU bug**. Discrepancies between CPU and GPU runs were purely an artifact of FP16 autocast precision combined with stochastic sampling.

### 4.5 Root Cause 5: Inability to Perform Multi-Turn Context Tracking
- **Label:** **CONFIRMED**
- **Evidence:**
  - Tested 10 multi-turn context retention prompts (e.g., Turn 1: `"My favorite color is green"`, Turn 2: `"What is my favorite color?"`).
  - Performance: **0/10 correct (100% Context Loss)**.
  - Investigation: The SFT training mixture (`sft_mixture_train.jsonl`) contains single-turn prompt-response pairs packaged as `"User: ...\nAssistant: ..."`. It contained **zero true multi-turn conversational trees** with alternating turns. The model was never supervised to attend back to earlier conversational turns to retrieve bound entities.

### 4.6 Root Cause 6: Complete Absence of Symbolic Reasoning / Factual Grounding
- **Label:** **CONFIRMED**
- **Evidence:**
  - Simple Arithmetic: 1/10 correct in greedy mode (`2+2=4` hit by co-occurrence; `15+27`, `50-18`, `8*7` completely failed).
  - Logical Inferences: 0/10 correct.
  - Reading Comprehension: 0/10 correct (echoes generic phrases from pretraining rather than answering from the provided context).
  - Neural networks at 38M parameter scale cannot perform parametric multi-step arithmetic without external neuro-symbolic tool execution (confirming Decision 001).

---

## 5. Summary of Investigated Hypotheses

| Hypothesis | Investigated Aspect | Verdict | Finding Summary |
| :--- | :--- | :---: | :--- |
| **H1: Pretraining Token Deficiency** | Volume of training tokens | **CONFIRMED** | 4.17M tokens is ~0.55% of Chinchilla optimal (750M). Model lacks factual density. |
| **H2: SFT Dataset Scale Deficit** | Quantity of conversational examples | **CONFIRMED** | 1,451 dialogues (63.3k supervised tokens) is insufficient to generalize dialogue intent. |
| **H3: Defective Loss Masking** | Gradient backpropagation audit | **NOT SUPPORTED** | Loss masking with `ignore_index=-100` is mathematically verified; 0 gradient on prompts. |
| **H4: Tokenizer Byte-Level Corruption** | Subword encoding / decoding | **NOT SUPPORTED** | 4096 BPE roundtrips with 100% UTF-8 fidelity; 0.00% UNK rate. |
| **H5: Delimiter Token Overload** | Token 2 collision | **CONFIRMED** | Token 2 acts as both PAD and EOS; causes premature or delayed termination. |
| **H6: Architectural Flaw in RoPE/GQA**| Attention & forward pass | **NOT SUPPORTED** | RoPE, GQA (8:4), RMSNorm, and SwiGLU forward passes are mathematically sound. |
| **H7: GPU Kernel / Driver Defect** | Hardware execution discrepancy | **NOT SUPPORTED** | CPU and GPU FP32 produce 100% identical logits and greedy generations. |
| **H8: Multi-Turn Attention Defect** | Multi-turn sequence formatting | **CONFIRMED** | SFT mixture contained single turns only; model cannot track cross-turn bindings. |
| **H9: Prompt Format Brittleness** | Role serialization sensitivity | **CONFIRMED** | Model fails completely if prompt deviates from `"User: ...\nAssistant:"`. |
| **H10: Parameter Satiation** | 38M capacity limit | **POSSIBLE** | 38M can learn fluent syntax, but cannot store extensive world knowledge. |

---

## 6. Reproducibility Instructions

To replicate these findings:
1. Benchmark Runner:
   ```powershell
   & D:\Project\ChakrView\.venv_gpu\Scripts\python.exe experiments\nr059_conversational_analysis\run_benchmarks_and_sweeps.py
   ```
2. CPU vs GPU Numerical Audit:
   ```powershell
   & D:\Project\ChakrView\.venv_gpu\Scripts\python.exe experiments\nr059_conversational_analysis\audit_cpu_gpu_divergence.py
   ```
3. Failure Classification & Micro-Experiments:
   ```powershell
   & D:\Project\ChakrView\.venv_gpu\Scripts\python.exe experiments\nr059_conversational_analysis\run_failure_classification_and_micro_exp.py
   ```
4. Output JSON logs are preserved in `experiments/nr059_conversational_analysis/`.
