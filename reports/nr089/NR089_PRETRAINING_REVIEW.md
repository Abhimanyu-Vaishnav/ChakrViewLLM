# NR-089 Pre-Training Review (Phase E Approval Gate)

1. **Parent Checkpoint:** `experiments/nr084/checkpoints/chakr_38m_nr084_best.pt` (`SHA-256` prefix `4f49bc6aef6e`, full hash in `NR089_DATASET_MANIFEST.json`).
2. **Dataset:** `data/sft/nr089/` (`6,400` train / `800` val, exact `50/50` NR-084 replay + NR-087 phrasing).
3. **Configuration:** `lr=1e-5`, `micro_batch=2`, `grad_accum=8`, `max_epochs=4`, `lambda_gate=0.5`, `lambda_attn=0.5`, `seed=8989`.
4. **Hardware Estimate:** `NVIDIA RTX A1000 6GB` (`~1.4 GB` peak VRAM).
5. **Canonical Artifacts:** `chakr_38m_nr072_v020.pt` (`805db0c1...`) and `vocab_4096/vocab.json` (`db4d6119...`) protected and unchanged.
6. **Status:** **AWAITING EXPLICIT USER APPROVAL BEFORE LAUNCHING TRAINING.**
