# MISSION NR-060: REASONING & COGNITIVE CURRICULUM SPECIFICATION

**Mission Reference:** NR-060  
**Phase:** 4 — Reasoning and Thinking Curriculum  
**Document Status:** Sealed Research Specification  
**Design Principle:** Epistemic Demarcation (Separation of Pure Neural Generalization vs. Deterministic Tool Execution)  
**Rule:** No external LLM-generated reasoning traces; only original, verifiable, structured curricula.  

---

## 1. Architectural Strategy & Grounding Principles

A 38M parameter autoregressive model cannot perform reliable multi-digit multiplication or formal theorem proving via parametric weight storage alone. Attempting to force pure neural memorization of complex arithmetic results in hallucinations.

ChakrView addresses reasoning through a **Staged Curriculum of 7 Distinct Cognitive Tracks**, combined with an explicit **Neuro-Symbolic Tool Trigger Interface** (Decision 001).

---

## 2. Seven Distinct Cognitive Tracks

### Track A: Basic Logical Thinking & Deduction
- **Core Skills:** Syllogistic deduction, conditional modus ponens/tollens, constraint satisfaction, binary truth consistency.
- **Example Task:**
  ```text
  User: Premise 1: All prime numbers greater than 2 are odd.
  Premise 2: 17 is a prime number greater than 2.
  Question: Is 17 odd or even?
  Assistant: According to Premise 1, any prime number greater than 2 is odd. Since 17 is a prime number greater than 2, 17 must be odd.
  ```
- **Evaluation Metric:** 100% exact deduction accuracy across 50 held-out syllogisms.

### Track B: Critical Thinking & Assumption Identification
- **Core Skills:** Separating fact from opinion, identifying unstated premises, detecting contradictions, recognizing false dichotomies.
- **Example Task:**
  ```text
  User: Statement: "Because sales dropped in July, the new marketing campaign must have failed." What hidden assumption is this argument making?
  Assistant: The argument assumes that the marketing campaign was the sole or primary factor influencing July sales, ignoring alternative causes such as seasonal consumer behavior or supply issues.
  ```
- **Evaluation Metric:** Detection rate of unstated assumptions against ground-truth rubric.

### Track C: Advanced Multi-Step Problem Decomposition
- **Core Skills:** Breaking down goal states into sequential subgoals, dependency mapping, constraint checking, step-by-step verification.
- **Curriculum Structure:** Level 1 (2 steps) $\to$ Level 2 (3–4 steps) $\to$ Level 3 (5+ steps with branch pruning).
- **Format:** Step-by-step structured numbered explanations followed by final synthesis.

### Track D: Mathematical Reasoning & Neuro-Symbolic Boundary
- **Pure Neural Scope:** Word problem semantic formulation, equation setup, operator classification, order of operations explanation.
- **Symbolic Scope (Calculator Router):** When arithmetic evaluation is required, the model emits an allowlisted routing trigger:
  ```text
  User: A store sells 14 notebooks for $6.50 each. What is the total revenue?
  Assistant: To find total revenue, we multiply the quantity (14) by the unit price ($6.50):
  <<calc: 14 * 6.50>>
  Total revenue is $91.00.
  ```
- **Evaluation Rule:** Pure neural setup is evaluated separately from tool-assisted numerical computation.

### Track E: Coding Comprehension, Debugging & Algorithmic Reasoning
- **Core Skills:** Tracing variable state in loops, diagnosing off-by-one errors, predicting exception handling paths, asymptotic complexity analysis.
- **Example Task:**
  ```text
  User: What is the return value of this Python code?
  def fn(x):
      return [i**2 for i in range(x) if i % 2 != 0]
  print(fn(6))
  Assistant: In range(6), the odd numbers are 1, 3, and 5. Squaring each yields 1, 9, and 25. Therefore, the return value is [1, 9, 25].
  ```
- **Evaluation Metric:** Exact match execution output prediction on held-out Python snippets.

### Track F: Reading Comprehension & Evidence-Based Extraction
- **Core Skills:** Fact extraction from bounded passages, recognizing when a passage does not contain an answer, resisting outside-knowledge hallucination.
- **Rule:** If the passage lacks the answer, the model must explicitly state: `"Based on the provided passage, this information is not mentioned."`

### Track G: Planning & Decision Analysis
- **Core Skills:** Goal definition, identifying resource constraints, generating alternative action plans, weighing trade-offs.

---

## 3. Curriculum Progression & Difficulty Staging

Training on the cognitive tracks is staged across 3 difficulty tiers:
1. **Tier 1 (Direct Inference):** Single-step questions with explicit premises.
2. **Tier 2 (Multi-Step Linear):** 2–3 step problems with intermediate state tracking.
3. **Tier 3 (Constrained Adversarial):** Problems containing distractor facts, missing premises, or contradictory inputs requiring explicit refusal or clarification.
