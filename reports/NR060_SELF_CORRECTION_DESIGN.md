# MISSION NR-060: SELF-CORRECTION & VERIFICATION SUBSYSTEM ARCHITECTURE

**Mission Reference:** NR-060  
**Phase:** 5 — Self-Correction and Verification Design  
**Document Status:** Sealed Engineering Specification  
**Design Principle:** Honest Demarcation (Second generation of the same answer is NOT self-correction; verification requires explicit, measurable verification cycles).  

---

## 1. Executive Concept & The Verification Loop

Autoregressive language models generate tokens greedily or with stochastic sampling, which often locks in early token errors (error accumulation).

ChakrView implements an **Auditable 4-Stage Verification Cycle**:

```
[User Query]
     │
     ▼
[Step 1: Draft Generation] ───────> Candidate Answer A_0
     │
     ▼
[Step 2: Fact & Constraint Audit] ─> Check: Constraints, Calculations, Entity Bindings
     │
     ├─► If all checks pass ────────> Return A_0
     │
     ▼
[Step 3: Discrepancy Identification] -> Explicit Error Statement E (e.g., "Step 2 computed 15+27=41, actual is 42")
     │
     ▼
[Step 4: Targeted Revision] ───────> Candidate Answer A_1 (conditioned on Prompt + A_0 + E)
```

---

## 2. Neural Self-Correction vs. Deterministic Tool Verification

| Verification Dimension | Pure Neural Verifier Scope | Deterministic Tool Scope |
| :--- | :--- | :--- |
| **Arithmetic Integrity** | Flags potential mismatch between problem text and equation setup. | Evaluates expression directly in sandboxed Python engine (`eval_safe`). |
| **Passage Consistency** | Verifies whether entities in candidate answer appear in source text. | Exact string matching / entity boundary check. |
| **Instruction Adherence** | Checks if negative constraints ("do not use the word X") were respected. | Regex token matching / word count assertions. |
| **Syntax Validity** | Evaluates code indentation and block structure. | Python AST parser (`ast.parse`) verifies valid syntax. |

---

## 3. Measurable Verification Metrics

To prevent "hallucinated self-correction" (where a model changes a correct answer to an incorrect one), the verifier is measured on:

1. **Error Detection Recall:** Percentage of genuine calculation/fact errors flagged.
2. **False Correction Rate:** Percentage of already correct answers needlessly altered.
3. **Net Improvement Rate:**
   $$\Delta_{\text{corr}} = \text{Accuracy}(A_1) - \text{Accuracy}(A_0)$$
   Acceptance Gate: $\Delta_{\text{corr}} > 0$ with False Correction Rate $< 5\%$.
4. **Latency Overhead:** Bounded to $\le 1.5\times$ base inference latency by skipping Step 4 when Step 2 produces zero error flags.
