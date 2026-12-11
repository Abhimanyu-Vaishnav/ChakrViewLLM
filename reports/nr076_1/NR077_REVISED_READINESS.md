# NR-077 — REVISED SFT TRAINING READINESS

**Status:** **PROPOSAL ONLY — NOT EXECUTED IN NR-076.1**  
**Baseline Checkpoint:** `chakr_38m_nr072_v020.pt` (`805db0c176fb199413e0147c93302026580e7fe4cbe59230add6779f486f6c5b`)  

- **Evidence:** Pure-neural nonce-entity copying is **0/120 (0.0%)**, while deterministic Hybrid FactStore is **110/120 (91.67%)** with **0** query-induced mutations.
- **Pilot Plan:** 500–1,000 steps on RTX A1000 6GB (`BS=4, L=384`, `lr=3e-5`), family-disjoint EN/HI/Hinglish entity-copying SFT dataset, response-only `-100` masking, `EOS=1` supervision, and rollback if held-out pure-neural recall does not exceed **25%**.
