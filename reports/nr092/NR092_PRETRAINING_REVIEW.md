# NR-092 Pre-Training Review (Approval Gate)

1. **Parent Checkpoint:** `checkpoints/nr089/chakr_38m_nr089_best.pt` (`SHA-256` prefix `74332acc4337`, `38,024,705` params).
2. **Dataset:** `data/sft/nr092/` (`6,400` train: `35%` NR-084 replay / `65%` NR-087 phrasing; `755` val; `0` train-val overlap).
3. **Configuration (`experiments/nr092/nr092_config.py`):** `lr=2e-5`, `micro_batch_size=2`, `grad_accum=8`, `max_epochs=3`, `lambda_gate=0.5`, `lambda_attn=0.5`, `seed=9292`.
4. **Hardware:** `NVIDIA RTX A1000 6GB` (`~1.4 GB` peak VRAM).
5. **Canonical Artifacts:** `chakr_38m_nr072_v020.pt` (`805db0c1...`) and `vocab_4096/vocab.json` (`db4d6119...`) unchanged.
6. **Future Training Command (DO NOT RUN WITHOUT AUTHORIZATION):**
   ```powershell
   .venv_gpu\Scripts\python.exe -c "import sys; sys.path.insert(0,'experiments/nr089'); sys.path.insert(0,'experiments/nr092'); from train_nr089 import run_training; from nr092_config import NR092_CONFIG; run_training(NR092_CONFIG)"
   ```
7. **Status:** **TRAINING NOT LAUNCHED — AWAITING EXPLICIT USER AUTHORIZATION.**
