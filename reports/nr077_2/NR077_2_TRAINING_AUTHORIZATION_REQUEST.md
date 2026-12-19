# NR-077.2 Training Authorization Request

- **Verdict:** **READY FOR SEPARATE TRAINING AUTHORIZATION**
- **Training Launched:** **NO**
- **Optimizer Updates:** **ZERO**
- **Recommended Config:** Config B (`lr=2e-5`, `batch_size=2`, `grad_accum=8`, `seq_len=512`, `epochs=3`)
- **Dataset:** `data/sft/nr077_1_1/` (`3,034` train / `379` val / `380` test)
- **Proposed Command (DO NOT RUN WITHOUT AUTHORIZATION):**
  ```powershell
  .venv_gpu\Scripts\python.exe chakrview/training/sft_engine.py --train data/sft/nr077_1_1/train.jsonl --val data/sft/nr077_1_1/validation.jsonl --init-ckpt release/chakrview-conversational-alpha-v0.2.0/chakr_38m_nr072_v020.pt --out-dir experiments/nr077_run --lr 2e-5 --batch-size 2 --grad-accum 8 --epochs 3
  ```
