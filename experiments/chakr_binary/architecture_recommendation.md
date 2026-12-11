# ChakrBinary Architecture Recommendation

1. Keep embeddings, `lm_head`, normalization layers, `PointerCopyGateHead`, and `ExperimentalRelevanceGate` in FP16/FP32.
2. Target only large FFN/attention linear projections for 1-bit quantization.
3. Native packed CPU SIMD / CUDA kernels are required before any inference speedup can be claimed.
