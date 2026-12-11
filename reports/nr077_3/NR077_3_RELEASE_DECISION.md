# NR-077.3 Release Decision

- **Release Decision:** **DO NOT RELEASE** (Keep NR-072 + Hybrid FactStore as active alpha; do NOT replace canonical weights or publish to Hugging Face).
- **Basis:** While Config B training converged cleanly (`train_loss`: `1.4729 -> 0.6146`, `val_loss`: `0.7205`, `test_loss`: `0.7838`, `peak_vram_mb`: `1345.94`), pure-neural entity-copying and abstention on novel nonce identifiers remained **`0/7`** (`probes_before=0/7`, `probes_after=0/7`). Loss reduction alone did not produce genuine neural entity copying.
