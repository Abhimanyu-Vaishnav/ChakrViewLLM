# MISSION NR-060: MULTI-TURN SFT DATASET ARCHITECTURE & DESIGN (10,000 DIALOGUES)

**Mission Reference:** NR-060  
**Phase:** 3 — Conversational SFT Foundation  
**Document Status:** Sealed Engineering Specification  
**Target Dialogue Trees:** 10,000 multi-turn interaction sequences  
**Target Supervised Token Volume:** $\ge 1,000,000$ active response tokens  
**Previous Baseline:** 1,451 single-turn dialogues (63,334 response tokens, 0/10 multi-turn context retention)  

---

## 1. Executive Summary & Root-Cause Remediation

In Mission NR-059, the conversational benchmark demonstrated:
1. **0/10 Context Retention:** The model failed 100% of context retrieval probes across multiple dialogue turns.
2. **Template Echoing:** Over-representation of identical prompt headers (`"User: Context: ..."`) caused rigid behavior.
3. **Severe Padding Waste:** 63.4% of SFT batch positions were zero-padded tensor positions.

This specification designs a **true multi-turn conversational dataset** of 10,000 dialogue trees spanning 2 to 5 alternating turns per interaction, packaged with sequence packing to maximize gradient throughput.

---

## 2. Multi-Turn Dialogue Schema & Structural Requirements

### 2.1 The Multi-Turn Interaction Tree Schema
Each conversational tree in the dataset adheres to a validated JSON schema:

```json
{
  "dialogue_id": "SFT-MT-00421",
  "category": "multi_turn_context_retention",
  "language": "Hinglish",
  "turns_count": 4,
  "turns": [
    {
      "turn_id": 1,
      "role": "user",
      "content": "Mera laptop start hone me 5 minute le raha hai, SSD upgrade karna theek rahega?"
    },
    {
      "turn_id": 2,
      "role": "assistant",
      "content": "Haan, agar aapke laptop me traditional HDD hai, toh SATA ya NVMe SSD install karne se boot time 15–20 seconds tak kam ho jayega aur overall system responsiveness kafi improve hogi."
    },
    {
      "turn_id": 3,
      "role": "user",
      "content": "Mere pass HP Pavilion 15 hai. Isme NVMe slot hota hai ya SATA?"
    },
    {
      "turn_id": 4,
      "role": "assistant",
      "content": "HP Pavilion 15 ke zyadatar modern variants (8th gen Intel ya Ryzen 2000 onwards) me ek dedicated M.2 NVMe slot aur ek 2.5-inch SATA bay dono hote hain. Exact compatibility ke liye aap laptop ka exact model number ya motherboard spec check kar sakte hain."
    }
  ]
}
```

---

## 3. The 10,000 Dialogue Composition Matrix

The SFT dataset is partitioned across 8 conversational dimensions and 3 language distributions:

| Dimension ID | Conversational Skill Focus | Target Share (%) | Dialogue Count | Turns per Tree | Primary Objective |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **S01** | **Multi-Turn Context & Entity Retention** | 20.0% | 2,000 | 3 – 5 | Track user attributes, preferences, numerical values, and reference resolution across turns. |
| **S02** | **Instruction Following & Format Adherence** | 15.0% | 1,500 | 2 – 3 | Strict execution of constraints: formatting (JSON, bullets), word limits, and negative constraints. |
| **S03** | **Clarification & Question Disambiguation** | 15.0% | 1,500 | 2 – 4 | Identify ambiguous prompts, ask clarifying questions, and adapt when user clarifies. |
| **S04** | **Step-by-Step Technical Problem Solving** | 15.0% | 1,500 | 3 – 5 | Coding bug walkthroughs, mathematical problem breakdowns, and structured procedural guidance. |
| **S05** | **Natural Multilingual Dialogue (Hindi/Hinglish)** | 15.0% | 1,500 | 2 – 4 | Culturally authentic Hindi Devanagari and Romanized Hinglish dialogues without repetitive loops. |
| **S06** | **User Correction & Assistant Adaptation** | 10.0% | 1,000 | 3 – 4 | Respond gracefully when the user corrects an assumption or provides updated parameters. |
| **S07** | **Honest Epistemic Uncertainty & Refusal** | 5.0% | 500 | 2 – 3 | State when information is insufficient or unverifiable, rather than hallucinating facts. |
| **S08** | **Greetings, Identity & Rapport** | 5.0% | 500 | 2 – 3 | Natural conversational openings and closings without robotic boilerplate. |
| **TOTAL** | **ChakrView Conversational SFT Mixture** | **100.0%** | **10,000** | **Avg 3.2 turns** | **$\ge 1,000,000$ Supervised Tokens** |

### Language Breakdown:
- **English:** 50% (5,000 dialogues)
- **Devanagari Hindi:** 25% (2,500 dialogues)
- **Hinglish (Roman Hindi):** 25% (2,500 dialogues)

---

## 4. Multi-Turn Response Loss Masking Engine

In a multi-turn conversation, **all user turns must be masked (`-100`)**, and **all assistant turns must be supervised (`CrossEntropyLoss`)**:

```python
# Multi-Turn Masking Logic
input_ids = [BOS_TOKEN_ID]
labels = [-100]

for turn in dialogue["turns"]:
    if turn["role"] == "user":
        u_text = f"User: {turn['content']}\nAssistant:"
        u_toks = tokenizer.encode(u_text)
        input_ids.extend(u_toks)
        labels.extend([-100] * len(u_toks))  # NEVER compute loss on user input
    elif turn["role"] == "assistant":
        a_text = f" {turn['content']}"
        a_toks = tokenizer.encode(a_text) + [EOS_TOKEN_ID]
        input_ids.extend(a_toks)
        labels.extend(a_toks)               # SUPERVISE assistant tokens and <EOS>
```

### Invariants:
1. Supervised tokens comprise $\approx 55\%$ of all active sequence positions (up from 17.1%).
2. The model learns to attend to prior turns while predicting only the current assistant utterance.
3. Every assistant response concludes with Token ID `1` (`<EOS>`), reinforcing hard termination.
