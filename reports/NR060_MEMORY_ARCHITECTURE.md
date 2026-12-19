# MISSION NR-060: MEMORY & MULTI-TURN CONTEXT SUBSYSTEM ARCHITECTURE

**Mission Reference:** NR-060  
**Phase:** 6 — Memory and Context Architecture  
**Document Status:** Sealed Engineering Specification  
**Design Invariant:** Inspectable, Decoupled Subsystem (User messages are NEVER silently converted into permanent memory; user-provided facts are strictly separated from model-generated inferences).  

---

## 1. Subsystem Architecture Overview

ChakrView's context memory is structured into 3 distinct, inspectable memory tiers:

```
┌──────────────────────────────────────────────────────────┐
│                   TIER 1: WORKING CONTEXT                │
│  - Active 256/512 token FIFO window                      │
│  - Formats: "User: ... \n Assistant: ..."                │
│  - In-RAM tensor storage; zero persistent footprint      │
└─────────────────────────────┬────────────────────────────┘
                              │ Exceeds token budget
                              ▼
┌──────────────────────────────────────────────────────────┐
│                   TIER 2: EPISODIC CONTEXT               │
│  - Session conversational turns summary                  │
│  - Rolling structured facts (key-value entity bindings)  │
│  - Preserved strictly in local JSON session state        │
└─────────────────────────────┬────────────────────────────┘
                              │ Explicit user confirmation
                              ▼
┌──────────────────────────────────────────────────────────┐
│                   TIER 3: LONG-TERM MEMORY               │
│  - Persistent user preferences & verified facts          │
│  - Provenance tracked: source timestamp, prompt ID       │
│  - Inspectable, editable, and deletable by user          │
└──────────────────────────────────────────────────────────┘
```

---

## 2. Key-Value Entity Tracking Specification

To solve the 100% context loss observed in NR-059 (where the model failed to remember `"My favorite color is green"` on the next turn), the Episodic Context Tracker maintains a deterministic entity binding table in JSON:

```json
{
  "session_id": "ses_20261130_001",
  "entities": {
    "user_name": {"value": "Amit", "confidence": 1.0, "source_turn": 1},
    "favorite_color": {"value": "green", "confidence": 1.0, "source_turn": 1},
    "project_deadline": {"value": "Friday", "confidence": 1.0, "source_turn": 3}
  },
  "summary_history": "User discussed their favorite color (green) and confirmed the project deadline is Friday."
}
```

When generating the prompt for Turn $N$:
If the conversation exceeds 200 tokens, the entity state is prepended to the prompt context as a verified fact prefix:
```text
System Context: The user's name is Amit. The user's favorite color is green. The project deadline is Friday.
User: What was my favorite color?
Assistant:
```

---

## 3. Privacy, Provenance & Conflict Resolution Rules

1. **User Approval Required for Tier 3:** The assistant cannot write to long-term memory without explicit user confirmation (e.g., `"Should I remember that you prefer Python over C++?"`).
2. **Conflict Resolution:** If Turn 5 states `"Actually my favorite color is blue"`, the Episodic Tracker detects an entity overwrite:
   - Old value archived with timestamp.
   - Active value updated to `"blue"`.
   - Assistant explicitly acknowledges: `"Updated your favorite color to blue."`
3. **No Private Leakage:** Memory files are stored strictly locally in `artifacts/memory/` and excluded from git and model uploads.
