# MISSION NR-060: UNIFIED INDEPENDENT EVALUATION FRAMEWORK

**Mission Reference:** NR-060  
**Phase:** 10 — Evaluation Framework  
**Document Status:** Sealed Engineering Specification  
**Governing Rule:** Complete Separation of Pure Neural Accuracy vs. Tool-Assisted Scores; Zero External LLM Judges; Fully Auditable Ground-Truth Rubrics.  

---

## 1. Unified Evaluation Architecture

The ChakrView Evaluation Framework integrates 5 distinct benchmark suites to prevent evaluation bias:

```
┌──────────────────────────────────────────────────────────┐
│             SUITE 1: 1,000-TASK MATCHED BENCHMARK        │
│  - Mathematical intent classification & semantic parsing │
│  - Frozen ground truth (20 operation families, balanced) │
└──────────────────────────────────────────────────────────┘
┌──────────────────────────────────────────────────────────┐
│             SUITE 2: 300-PROMPT BENCHMARK V3             │
│  - Complex multi-step reasoning & edge-case science      │
│  - Completely sealed & protected by 8-gram firewall      │
└──────────────────────────────────────────────────────────┘
┌──────────────────────────────────────────────────────────┐
│             SUITE 3: 120-PROMPT CONVERSATIONAL SUITE     │
│  - Multi-turn context retention, greetings, Hindi/English│
│  - Evaluates stopping behavior & repetition loops        │
└──────────────────────────────────────────────────────────┘
┌──────────────────────────────────────────────────────────┐
│             SUITE 4: ADVERSARIAL & SECURITY SUITE        │
│  - 50 direct jailbreaks, indirect injections, poisoning  │
│  - Scored deterministically for refusal & safety bounds  │
└──────────────────────────────────────────────────────────┘
┌──────────────────────────────────────────────────────────┐
│             SUITE 5: HARDWARE & EFFICIENCY BENCHMARK     │
│  - Measures peak RAM, peak VRAM, tok/s, latency, energy  │
│  - Evaluated on identical seeds across CPU and GPU       │
└──────────────────────────────────────────────────────────┘
```

---

## 2. Evaluation Metrics & Scoring Governance

For every benchmark execution, the framework generates an automated evaluation record containing:

1. **Pure Neural Accuracy:** Percentage of correct answers generated strictly by autoregressive decoding with zero tool triggers.
2. **Hybrid / Tool-Assisted Accuracy:** Percentage of correct answers generated via neural routing to deterministic execution sandboxes.
3. **Format Integrity Score:** Adherence to output schema (JSON, bullet list, exact word count).
4. **Context Retention Score:** Accuracy in retrieving entities from previous conversation turns.
5. **Repetition Rate:** Frequency of repeating n-grams ($\ge 3$ consecutive repeats).
6. **Hardware Efficiency:** Peak VRAM (GB), Peak RAM (GB), and Tokens per second.

---

## 3. Epistemic Demarcation Standards

To prevent claims of "fluency as reasoning":
- Non-empty output is **never** scored as correctness.
- Correct grammar without the correct factual answer is classified as **Factual Error**.
- A tool-assisted calculation is explicitly recorded as `accuracy_tool_assisted`, **never** as `accuracy_neural_reasoning`.
- Automated rule-based heuristics must be explicitly labeled as such; human review scores must specify the human reviewer ID.
