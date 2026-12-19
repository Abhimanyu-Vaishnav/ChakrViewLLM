# NR-081 Training Proposal (Requires Separate Authorization)
- **Dataset:** `data/sft/nr079/` (`4,800` train / `600` val / `600` test, `ConversationManager`-aligned).
- **Init Checkpoint:** `chakr_38m_m1000_exp1_best.pt` + `PointerCopyGateHead`.
- **Objective:** `lm_loss + 0.5 * gate_loss + 0.5 * attention_loss`.
- **Config:** `lr=2e-5`, `micro_batch=2`, `grad_accum=8`, `max_epochs=6`, `early_stopping=2`, `RTX A1000 6GB` (`~1.4 GB` VRAM).
- **Evaluation:** Locked 200-case neural-only benchmark (`FactStore` disabled) + 50 realistic conversations.
