# MISSION NR-059: NEXT TRAINING BLUEPRINT & IMPROVEMENT ROADMAP

**Mission Reference:** NR-059  
**Date:** 30 November 2026  
**Document Purpose:** Prioritized, evidence-based engineering blueprint for the next ChakrView pretraining and conversational fine-tuning cycles.  
**Prerequisites:** All proposals in this document are derived directly from the forensic findings in [NR059_CONVERSATIONAL_FAILURE_ANALYSIS.md](file:///d:/Project/ChakrView/reports/NR059_CONVERSATIONAL_FAILURE_ANALYSIS.md).

---

## 1. Executive Strategy & Prioritization Matrix

To evolve ChakrView from an experimental alpha preview (`v0.10.0-alpha.1`) into a genuinely capable small language model, the research program must address the **primary limiting factor**: token scale deficiency, followed by conversational data composition and tokenization contracts.

### Priority Level Definitions:
- **P0 (Mandatory Preflight Fixes):** Must be implemented and sealed prior to launching any new training run.
- **P1 (High-Impact Scaled Pretraining):** Foundational data expansion required for semantic grounding.
- **P2 (Conversational SFT Architecture):** Dialogue mixture and multi-turn restructuring.
- **P3 (Inference & Neuro-Symbolic Integration):** Runtime enhancements and deterministic routing.

---

## 2. Phase-by-Phase Improvement Blueprint

### A. Required Fixes Before Any Next Training Run (Priority P0)

#### 1. Resolve Special Token Contract & Disentangle Token ID 2
- **Finding:** Token ID `2` is overloaded as both padding `<PAD>` and end-of-utterance `<turn_end>`, causing termination ambiguities.
- **Action Plan:**
  - Introduce an explicit dedicated turn-end token `<turn_end>` or designate Token ID `1` (`<EOS>`) strictly for utterance termination.
  - Keep Token ID `2` strictly for sequence padding (`<PAD>`).
  - Update data loaders (`Dataset`) so that sequences terminate on `<EOS>` (Token 1), while padding positions use `<PAD>` (Token 2).
- **Acceptance Criteria:**
  - Tokenizer configuration clearly maps: `BOS: 0`, `EOS: 1`, `PAD: 2`.
  - In training and generation, the model terminates exclusively on `EOS: 1`. Zero ambiguity with `PAD: 2`.

#### 2. Sequence Packing & Zero-Padding Reduction
- **Finding:** In SFT, 63.4% of all tensor positions were zero-padding tokens (`PAD`), wasting two-thirds of compute and gradient capacity.
- **Action Plan:**
  - Implement sequence concatenation with cross-entropy attention masking (packing multiple short dialogues into each 256 or 512 context block separated by `<EOS>`).
  - Eliminate standalone padded rows.
- **Acceptance Criteria:**
  - Active supervised response tokens comprise $> 75\%$ of total SFT batch positions (up from 17.1%).

---

### B. Foundation Pretraining Corpus Expansion (Priority P1)

#### 1. Expand Pretraining Pool to $\ge 50$M Clean Tokens (Corpus V7)
- **Finding:** 38M model was pretrained on only 4.17M tokens (0.11 tokens/parameter). Chinchilla scaling requires at least 20 tokens/parameter ($\sim 750$M tokens), with 50M being the minimum threshold for stable English/Hindi syntactic transfer.
- **Action Plan:**
  - Ingest high-quality open-source permissive data sources:
    - English STEM expository prose (OpenStax textbooks, arXiv scientific abstracts).
    - Permissive Python/C++ code documentation and algorithms.
    - Curated Devanagari Hindi educational literature and encyclopedic entries.
    - Conversational pretraining transcripts (uncontaminated with benchmark items).
  - Enforce the NR-057 contamination exclusion firewall protecting Benchmark V1, V2, and V3 items.
- **Acceptance Criteria:**
  - Corpus V7 reaches $\ge 50,000,000$ verified clean tokens.
  - 0.00% UNK rate on 4096 Byte-Level BPE tokenizer.
  - Zero 8-gram benchmark contamination.

#### 2. Multi-Epoch Pretraining Schedule
- **Finding:** 1 epoch (1,305 steps) leaves the model in an underfitted state where loss is actively decaying ($2.9562$).
- **Action Plan:**
  - Train 38M architecture for 5 to 10 epochs on Corpus V7 (or equivalent $10^5$ optimizer steps).
  - Use cosine learning rate decay with minimum LR at 10% of peak ($2.5 \times 10^{-4} \to 2.5 \times 10^{-5}$).
- **Acceptance Criteria:**
  - Pretraining validation loss decays below **2.0000** (Perplexity $< 7.4$).
  - Validation next-token accuracy exceeds **55%**.

---

### C. Conversational SFT Mixture Redesign (Priority P1 / P2)

#### 1. Scale SFT Dataset to $\ge 25,000$ Dialogues
- **Finding:** 1,451 dialogues (63.3k supervised tokens) is three orders of magnitude below industry standard SFT datasets, resulting in extreme prompt brittleness and template recitation.
- **Action Plan:**
  - Synthesize and curate a multi-domain conversational dataset of at least 25,000 verified interactions:
    - 50% English instructional, reasoning, and conversational dialogue.
    - 25% Devanagari Hindi cultural, educational, and conversational dialogue.
    - 25% Hinglish natural conversational interactions.
  - Ensure prompt diversity: Avoid homogeneous prompt prefixes (`"User: Context: ..."`).
- **Acceptance Criteria:**
  - Total supervised response tokens exceed $\ge 1,000,000$ tokens.
  - Verified 0% 8-gram overlap with Benchmark V3.

#### 2. Introduce True Multi-Turn Dialogue Sequences
- **Finding:** The model scored 0/10 in context retention because the SFT dataset contained exclusively single-turn pairs.
- **Action Plan:**
  - Structure SFT dialogues with 2 to 5 sequential turns:
    ```
    User: My favorite color is green.
    Assistant: Green is a wonderful color!
    User: What was my favorite color?
    Assistant: Your favorite color is green.
    ```
  - Apply response-only loss masking to **all** assistant turns while masking all user turns with `-100`.
- **Acceptance Criteria:**
  - Multi-turn context retention on benchmark prompts exceeds **70%**.

---

### D. Architectural & Context Window Experiments (Priority P2 / P3)

#### 1. Context Window Extension from 256 to 512
- **Finding:** The 256-token context window is severely constrained for multi-turn conversations and reading comprehension.
- **Action Plan:**
  - Activate `max_seq_len: 512` in `Genesis38MConfig`.
  - Re-compute RoPE frequencies for 512 positions.
  - Train with sequence length 512 during pretraining.
- **Acceptance Criteria:**
  - Full 512 context sustained in VRAM under batch size 16 on RTX A1000 GPU ($< 4.5$ GB peak).

#### 2. Strict Neuro-Symbolic Boundary Integration
- **Finding:** The 38M neural model fails 90% of basic arithmetic and reading comprehension questions.
- **Action Plan:**
  - Formally implement Decision 001 in the conversational pipeline: Train the model to emit tool routing triggers (e.g., `<<calc: 15 + 27>>`) rather than guessing numbers.
  - Pass mathematical operations to the sandboxed Python execution engine.
- **Acceptance Criteria:**
  - Simple arithmetic accuracy increases from 10% to **100%** via deterministic tool routing.

---

### E. Inference & Decoding Improvements (Priority P2)

#### 1. Adaptive Repetition Penalty & Temperature Calibration
- **Finding:** Fixed repetition penalty of 1.15 suppresses loops but causes drift; greedy causes loops.
- **Action Plan:**
  - Default decoding hyperparameters for small models:
    - `temperature = 0.4` (lower entropy prevents drift while avoiding exact argmax collapse).
    - `top_k = 20`.
    - `top_p = 0.85`.
    - `repetition_penalty = 1.10`.
    - `min_new_tokens = 4` (prevents 1-token premature halts).
- **Acceptance Criteria:**
  - Repetition loops $< 2\%$ without causing tangential semantic drift.

---

## 3. Measurable Acceptance Gates for Mission NR-060

| Stage Gate | Metric / Artifact | Baseline (CV-24H) | Target Gate for NR-060 |
| :--- | :--- | :---: | :---: |
| **Gate 1: Special Tokens** | Delimiter Invariance | Overloaded Token 2 | Dedicated EOS (Token 1) & PAD (Token 2) |
| **Gate 2: Pretraining Scale** | Usable Token Volume | 4.17M tokens | $\ge 25\text{M} - 50\text{M}$ tokens |
| **Gate 3: Pretraining Loss** | Validation Loss / PPL | 2.9562 / 19.22 | $< 2.2000$ / $< 9.0$ |
| **Gate 4: SFT Scale** | Supervised Dialogue Count | 1,451 dialogues (63.3k tok) | $\ge 10,000$ dialogues ($> 500\text{k}$ tok) |
| **Gate 5: Multi-Turn Retention**| Context Retention Benchmark | 0 / 10 (0.0%) | $\ge 6 / 10$ (60.0%) |
| **Gate 6: Greedy Repetition** | Infinite Loop Rate | 39.2% | $< 5.0\%$ |
| **Gate 7: Format Resilience** | Deviant Prompt Acceptance | 0.0% | $\ge 50.0\%$ |

---

## 4. Immediate Next Step

**Do NOT launch training.**  
The immediate recommended mission is **Mission NR-060: Special Token & Multi-Turn SFT Mixture Preparation**, which will build the restructured token contract, pack the dataset, and prepare Corpus V7 before any GPU hours are expended.
