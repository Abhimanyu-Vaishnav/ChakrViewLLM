# NR-076.7 Phase C: Neural Memory Diagnosis

## Controlled Diagnostic Findings (`NR076_7_MEMORY_DIAGNOSTICS.json`)
1. **30-Turn Context Truncation (Category A):** `entity_in_neural_prompt = False` — `PRJ-KAVACH-731` is dropped from the recent-turn window when fitting within `max_context_tokens - reserve_gen_tokens`.
2. **Archived Summary Entity Loss (Category C):** `entity_in_memory_prompt = False` — `mgr.archived_summary` does not preserve `PRJ-KAVACH-731` across 20+ filler turns.
3. **Immediate 1-Turn Copy Failure (Category D):** `immediate_1turn_exact_match = False` — even when `PRJ-KAVACH-731` is directly present in the 1-turn prompt, NR-072 (`chakr_38m_nr072_v020.pt`) fails to copy the novel identifier.
