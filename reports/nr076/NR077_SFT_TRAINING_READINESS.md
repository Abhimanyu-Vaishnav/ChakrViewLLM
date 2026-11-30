# NR-077 — PURE-NEURAL ENTITY-COPYING SFT TRAINING READINESS PROPOSAL

**Status:** **PROPOSAL ONLY — NOT EXECUTED IN NR-076**  
**Base Checkpoint:** `chakr_38m_nr072_v020.pt` (37,499,392 params, `ChakrGenesis38M`)  

1. **Dataset Architecture:** 2,000+ diverse entity-copying & correction dialogues balanced across English (40%), Hindi Devanagari (30%), and Hinglish (30%), covering exact-copy, delayed recall, multi-entity (`Project A` vs `Project B`), explicit corrections, and negative/ambiguous cases.
2. **Objective & Splits:** Response-only `-100` masking, `EOS=1` supervision, `PAD=2` masking, disjoint `family_id` Train/Val/Test splits, and nonce-based held-out evaluation.
3. **RTX A1000 6GB Pilot Config:** `BS=4`, `L=384`, `lr=3e-5`, 500–1,000 steps, with rollback to `chakr_38m_nr072_v020.pt` if pure-neural held-out recall does not improve.
4. **Acceptance Gate:** Pure-neural exact recall on held-out nonce entities must exceed **25%** without deterministic `FactStore` assistance.
