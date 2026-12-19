# ChakrBinary Feasibility Report (NR-116)

**Verdicts:** `BINARY_STORAGE_FEASIBLE` | `BINARY_LINEAR_PROTOTYPE_VALIDATED` | `QUANTIZATION_QUALITY_RISK_HIGH` | `PERFORMANCE_ADVANTAGE_NOT_DEMONSTRATED` | `FURTHER_RESEARCH_REQUIRED`

## 1. Measured Quantization & Compression (`quantization_results.json`)
- **Compression Ratio:** `28.44x` vs FP32 (`1.125` bits/weight, group size 128 + FP16 scale).
- **Numerical Error (`512x512`):** `cosine_sim = 0.7998`, `mean_abs_err = 0.4788`, `max_abs_err = 3.9499`.

## 2. Measured Latency (`benchmark_results.json`, `512 -> 2048`, `NVIDIA RTX A1000 6GB`)
- **CPU:** `FP32 = 0.8451 ms` vs `BinaryLinear (dequantize-then-multiply) = 1.946 ms` (`NOT_IMPLEMENTED`: native 1-bit CPU SIMD kernel).
- **CUDA:** `FP16 = 0.0885 ms` vs `BinaryLinear (dequantize-then-multiply) = 0.5903 ms` (`NOT_IMPLEMENTED`: native 1-bit CUDA kernel).

## 3. Theoretical Weight-Only Storage (`memory_estimates.json`)
- **38M:** `0.0050 GB` (`~5.1 MB`) | **27B:** `3.5361 GB` (weights only; excludes activations, KV cache, and runtime buffers).
- **27B on 4GB VRAM:** `THEORETICAL` (weight-only `3.54 GB` leaves `< 0.5 GB` for KV cache/activations; not demonstrated).
