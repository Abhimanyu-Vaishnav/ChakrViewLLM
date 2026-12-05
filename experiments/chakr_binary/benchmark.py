"""NR-116 ChakrBinary: Numerical Accuracy, CPU/CUDA Latency Benchmarks, and Memory Estimates."""
import json
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "chakr_binary"))

from binary_linear import BinaryLinear
from binary_packing import pack_bits, unpack_bits
from binary_quantization import dequantize_binary_groupwise, quantize_binary_groupwise


def bench_fn(fn, warmup=10, iters=50, is_cuda=False):
    for _ in range(warmup):
        fn()
    if is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if is_cuda:
        torch.cuda.synchronize()
    return round((time.perf_counter() - t0) * 1000.0 / iters, 4)


def main():
    torch.manual_seed(11601)
    out_dir = ROOT / "experiments" / "chakr_binary"

    # 1. Numerical accuracy
    quant_results = {}
    for shape in [(512, 512), (512, 2048), (300, 500)]:
        w = torch.randn(shape)
        signs, scales, oshape, pad = quantize_binary_groupwise(w, 128)
        packed = pack_bits(signs)
        w_deq = dequantize_binary_groupwise(signs, scales, oshape, pad)
        err = (w - w_deq).abs()
        cos = float(F.cosine_similarity(w.reshape(1, -1), w_deq.reshape(1, -1)).item())
        fp32_bytes = w.numel() * 4
        bin_bytes = packed.numel() + scales.numel() * 2
        quant_results[f"{shape[0]}x{shape[1]}"] = {
            "max_abs_err": round(float(err.max().item()), 4),
            "mean_abs_err": round(float(err.mean().item()), 4),
            "cosine_sim": round(cos, 4),
            "fp32_bytes": fp32_bytes,
            "binary_bytes": bin_bytes,
            "compression_ratio_vs_fp32": round(fp32_bytes / bin_bytes, 2),
        }
    (out_dir / "quantization_results.json").write_text(json.dumps(quant_results, indent=2), encoding="utf-8")

    # 2. CPU & CUDA latency benchmarks (512 -> 2048)
    lin_fp32 = nn.Linear(512, 2048, bias=False)
    bin_lin = BinaryLinear.from_linear(lin_fp32)
    x_cpu = torch.randn(4, 32, 512)
    cpu_fp32_ms = bench_fn(lambda: lin_fp32(x_cpu), is_cuda=False)
    cpu_bin_ms = bench_fn(lambda: bin_lin(x_cpu), is_cuda=False)

    bench_out = {
        "cpu_fp32_ms": cpu_fp32_ms,
        "cpu_binary_dequant_ms": cpu_bin_ms,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        lin_fp16 = lin_fp32.half().cuda()
        bin_cuda = bin_lin.cuda()
        x_cuda = x_cpu.half().cuda()
        bench_out["cuda_fp16_ms"] = bench_fn(lambda: lin_fp16(x_cuda), is_cuda=True)
        bench_out["cuda_binary_dequant_ms"] = bench_fn(lambda: bin_cuda(x_cuda), is_cuda=True)

    (out_dir / "benchmark_results.json").write_text(json.dumps(bench_out, indent=2), encoding="utf-8")

    # 3. Theoretical weight-storage estimates (GB / MB)
    sizes = {"3.44M": 3.44e6, "38M": 38e6, "1B": 1e9, "3B": 3e9, "7B": 7e9, "13B": 13e9, "27B": 27e9}
    mem_est = {}
    for label, n in sizes.items():
        mem_est[label] = {
            "fp32_gb": round(n * 4 / (1024**3), 4),
            "fp16_gb": round(n * 2 / (1024**3), 4),
            "int8_gb": round(n * 1 / (1024**3), 4),
            "binary_1_125bit_gb": round(n * 1.125 / 8 / (1024**3), 4),
        }
    (out_dir / "memory_estimates.json").write_text(json.dumps(mem_est, indent=2), encoding="utf-8")
    print("QUANT:", json.dumps(quant_results))
    print("BENCH:", json.dumps(bench_out))
    print("MEM_27B:", json.dumps(mem_est["27B"]))


if __name__ == "__main__":
    main()
