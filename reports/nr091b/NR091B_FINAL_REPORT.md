# NR-091B Final Report: Copy-Gate Label, Supervision & Evaluation Integrity Audit

- **Summary:** Gate mathematics, masking, and gradient flow are verified sound (`q_proj=0.191`, `k_proj=0.3071`, `gate_proj=0.0425`). The high `false_vocab_gen_rate` in NR-089 (`p_gen_mandatory_copy = 0.9897`) is genuine **MODEL BEHAVIOR** caused by the `50/50` replay mixture, not an implementation or metric bug.
- **Canonical Artifacts:** `chakr_38m_nr072_v020.pt` and `vocab_4096/vocab.json` unchanged (`NR091B_ARTIFACT_HASHES.json`).
- **Training Status:** **NOT LAUNCHED** (no `optimizer.step()`, no NR-092 started).
