# NR-148 Reproducibility Report

- PyTorch CPU/CUDA inference via `chakrview.ChakrViewSession` is deterministic (`generate_greedy`, `torch.inference_mode()`).
- GGUF external-runtime reproducibility is `BLOCKED` due to custom `PointerCopyGateHead`.
