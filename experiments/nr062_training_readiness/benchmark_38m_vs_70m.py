"""NR-062 Phase 7: Isolated empirical diagnostic benchmarking comparing ChakrGenesis38M vs ChakrGenesis70M.
Measures parameters, forward/backward execution, peak VRAM, CPU memory, optimizer footprint, and throughput.
"""

import os
import sys
import time
import json
import torch
import torch.nn as nn
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "artifacts" / "huggingface" / "chakrview-conversational-alpha"))

from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M


def benchmark_architecture():
    print("==================================================")
    print("NR-062 PHASE 7: 38M VS 70M ARCHITECTURE DIAGNOSTIC")
    print("==================================================")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing diagnostic on: {device}")
    if device.type == "cuda":
        print(f"Device Name: {torch.cuda.get_device_name(0)}")
        print(f"Total VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")

    # 1. Config A: ChakrGenesis38M
    cfg_38m = Genesis38MConfig(
        vocab_size=4096,
        d_model=512,
        n_layers=12,
        n_q_heads=8,
        n_kv_heads=4,
        hidden_dim=1408,
        max_seq_len=512,
        tie_embeddings=True
    )

    # 2. Config B: ChakrGenesis70M Candidate
    cfg_70m = Genesis38MConfig(
        vocab_size=4096,
        d_model=640,
        n_layers=15,
        n_q_heads=10,
        n_kv_heads=5,
        hidden_dim=1728,
        max_seq_len=512,
        tie_embeddings=True
    )

    configs = [("ChakrGenesis38M", cfg_38m), ("ChakrGenesis70M", cfg_70m)]
    results = {}

    batch_size = 4
    seq_len = 256

    for name, cfg in configs:
        print(f"\n--- Benchmarking {name} ---")
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        model = ChakrGenesis38M(cfg).to(device)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        print(f"  Total Parameters: {total_params:,} ({total_params/1e6:.2f}M)")

        # Theoretical Memory Accounting
        # Weights (FP32 = 4 bytes/param, BF16/FP16 = 2 bytes)
        fp32_weights_mb = total_params * 4 / (1024 * 1024)
        adam_optimizer_mb = total_params * 8 / (1024 * 1024) # 2 states (m, v) * 4 bytes
        grad_mb = total_params * 4 / (1024 * 1024)

        # Isolated Forward + Backward Pass (Micro-diagnostic: 5 steps)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        input_ids = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)
        labels = input_ids.clone()

        # Warmup
        logits = model(input_ids)[0]
        loss = nn.functional.cross_entropy(logits.view(-1, cfg.vocab_size), labels.view(-1))
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Timed Execution
        t0 = time.time()
        n_steps = 10
        for _ in range(n_steps):
            logits = model(input_ids)[0]
            loss = nn.functional.cross_entropy(logits.view(-1, cfg.vocab_size), labels.view(-1))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.time() - t0
        tokens_processed = n_steps * batch_size * seq_len
        tok_per_sec = tokens_processed / elapsed

        peak_vram_mb = torch.cuda.max_memory_allocated(0) / (1024*1024) if device.type == "cuda" else 0.0

        print(f"  Peak VRAM (BS={batch_size}, L={seq_len}): {peak_vram_mb:.2f} MB")
        print(f"  Training Step Time: {elapsed/n_steps*1000:.2f} ms/step")
        print(f"  Empirical Throughput: {tok_per_sec:.1f} tokens/sec")

        results[name] = {
            "parameters": total_params,
            "trainable_parameters": trainable_params,
            "fp32_model_weights_mb": round(fp32_weights_mb, 2),
            "adamw_states_mb": round(adam_optimizer_mb, 2),
            "gradients_mb": round(grad_mb, 2),
            "total_static_training_footprint_mb": round(fp32_weights_mb + adam_optimizer_mb + grad_mb, 2),
            "diagnostic_peak_vram_mb": round(peak_vram_mb, 2),
            "step_time_ms": round(elapsed / n_steps * 1000, 2),
            "throughput_tokens_per_sec": round(tok_per_sec, 2),
            "fits_in_6gb_vram": peak_vram_mb < 5500
        }

        del model, optimizer, input_ids, labels
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_file = PROJECT_ROOT / "reports" / "architecture_comparison_38m_70m.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDiagnostic finished! Saved results to {out_file}")


if __name__ == "__main__":
    benchmark_architecture()
