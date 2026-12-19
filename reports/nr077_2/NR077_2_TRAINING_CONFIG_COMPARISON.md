# NR-077.2 Training Configuration Comparison

| Config | LR | Micro-Batch | Grad Accum | Effective Batch | Seq Len | Epochs | Weight Decay | Warmup | Grad Clip | Precision |
|---|---|---|---|---|---|---|---|---|---|---|
| **A (Conservative)** | `1e-5` | `2` | `8` | `16` | `512` | `2` | `0.01` | `10%` | `1.0` | `fp32` |
| **B (Recommended)** | `2e-5` | `2` | `8` | `16` | `512` | `3` | `0.01` | `10%` | `1.0` | `bf16/fp16` |
| **C (Aggressive)** | `5e-5` | `4` | `4` | `16` | `512` | `3` | `0.01` | `5%` | `1.0` | `bf16/fp16` |

**Recommendation:** **Config B** (`lr=2e-5`, `micro_batch=2`, `grad_accum=8`, `seq_len=512`, `3 epochs`) balances convergence speed and stability within the 6 GB VRAM envelope.
