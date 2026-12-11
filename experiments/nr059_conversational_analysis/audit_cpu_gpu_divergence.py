"""NR-059 Phase 6: Precise CPU vs GPU Numerical & Determinism Investigation.

Compares:
1. Exact model logits on identical input token tensor across CPU (float32) and GPU (float32 & float16).
2. Logit difference metrics: Max Absolute Error (MAE), Mean Squared Error (MSE), Cosine Similarity.
3. First-token prediction and top-5 probability rankings.
4. Autoregressive greedy generation divergence step across identical seeds and precision.
"""

import sys
import os
import json
import torch
import torch.nn.functional as F
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "artifacts" / "huggingface" / "chakrview-conversational-alpha"))

from modeling_chakrgenesis import ChakrGenesis38M, Genesis38MConfig
from tokenization_chakrview import load_tokenizer_artifacts
import safetensors.torch

SAFETENSORS_PATH = str(PROJECT_ROOT / "artifacts" / "huggingface" / "chakrview-conversational-alpha" / "model.safetensors")
TOKENIZER_DIR = str(PROJECT_ROOT / "data" / "experiments" / "vocab_4096")
OUT_DIR = PROJECT_ROOT / "experiments" / "nr059_conversational_analysis"


def run_cpu_gpu_comparison():
    print("==================================================")
    print("PHASE 6: CPU VS GPU NUMERICAL DIVERGENCE AUDIT")
    print("==================================================")

    if not torch.cuda.is_available():
        print("CUDA is not available on this system. Skipping GPU comparison.")
        return

    # Load CPU Model (float32)
    config = Genesis38MConfig()
    model_cpu = ChakrGenesis38M(config).to("cpu")
    safetensors.torch.load_model(model_cpu, SAFETENSORS_PATH, strict=True)
    model_cpu.eval()

    # Load GPU Model (float32)
    model_gpu = ChakrGenesis38M(config).to("cuda")
    safetensors.torch.load_model(model_gpu, SAFETENSORS_PATH, strict=True)
    model_gpu.eval()

    tokenizer, _ = load_tokenizer_artifacts(TOKENIZER_DIR)

    test_prompts = [
        "User: Hello! Who are you?\nAssistant:",
        "User: नमस्ते, आप कौन हैं?\nAssistant:",
        "User: What is 2 + 2?\nAssistant:",
        "User: How do you define a function in Python?\nAssistant:"
    ]

    divergence_records = []

    for prompt in test_prompts:
        tokens = tokenizer.encode(prompt)
        input_cpu = torch.tensor([tokens], dtype=torch.long, device="cpu")
        input_gpu = torch.tensor([tokens], dtype=torch.long, device="cuda")

        with torch.no_grad():
            out_cpu = model_cpu(input_cpu)
            logits_cpu = out_cpu[0] if isinstance(out_cpu, tuple) else out_cpu
            last_logits_cpu = logits_cpu[0, -1, :].clone()

            # GPU float32
            out_gpu = model_gpu(input_gpu)
            logits_gpu = out_gpu[0] if isinstance(out_gpu, tuple) else out_gpu
            last_logits_gpu_fp32 = logits_gpu[0, -1, :].clone().cpu()

            # GPU float16 autocast (as used in inference_package.py)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                out_gpu_fp16 = model_gpu(input_gpu)
                logits_gpu_fp16 = out_gpu_fp16[0] if isinstance(out_gpu_fp16, tuple) else out_gpu_fp16
                last_logits_gpu_fp16 = logits_gpu_fp16[0, -1, :].clone().cpu().float()

        # Compare CPU fp32 vs GPU fp32
        diff_fp32 = (last_logits_cpu - last_logits_gpu_fp32).abs()
        max_err_fp32 = diff_fp32.max().item()
        cos_sim_fp32 = F.cosine_similarity(last_logits_cpu.unsqueeze(0), last_logits_gpu_fp32.unsqueeze(0)).item()

        # Compare CPU fp32 vs GPU fp16 (autocast)
        diff_fp16 = (last_logits_cpu - last_logits_gpu_fp16).abs()
        max_err_fp16 = diff_fp16.max().item()
        cos_sim_fp16 = F.cosine_similarity(last_logits_cpu.unsqueeze(0), last_logits_gpu_fp16.unsqueeze(0)).item()

        top5_cpu = torch.topk(last_logits_cpu, 5)
        top5_gpu_fp32 = torch.topk(last_logits_gpu_fp32, 5)
        top5_gpu_fp16 = torch.topk(last_logits_gpu_fp16, 5)

        first_tok_cpu = top5_cpu.indices[0].item()
        first_tok_gpu_fp32 = top5_gpu_fp32.indices[0].item()
        first_tok_gpu_fp16 = top5_gpu_fp16.indices[0].item()

        record = {
            "prompt": prompt,
            "max_abs_err_cpu_vs_gpu_fp32": max_err_fp32,
            "cosine_sim_cpu_vs_gpu_fp32": cos_sim_fp32,
            "max_abs_err_cpu_vs_gpu_fp16": max_err_fp16,
            "cosine_sim_cpu_vs_gpu_fp16": cos_sim_fp16,
            "first_token_cpu": first_tok_cpu,
            "first_token_gpu_fp32": first_tok_gpu_fp32,
            "first_token_gpu_fp16": first_tok_gpu_fp16,
            "first_token_decoded_cpu": repr(tokenizer.decode([first_tok_cpu])),
            "first_token_decoded_gpu_fp32": repr(tokenizer.decode([first_tok_gpu_fp32])),
            "first_token_decoded_gpu_fp16": repr(tokenizer.decode([first_tok_gpu_fp16])),
            "top5_tokens_cpu": top5_cpu.indices.tolist(),
            "top5_tokens_gpu_fp32": top5_gpu_fp32.indices.tolist(),
            "top5_tokens_gpu_fp16": top5_gpu_fp16.indices.tolist()
        }
        divergence_records.append(record)

        print(f"\nPrompt: {prompt.strip()}")
        print(f"  CPU fp32 vs GPU fp32: Max Err={max_err_fp32:.6f}, CosSim={cos_sim_fp32:.6f}")
        print(f"  CPU fp32 vs GPU fp16 (autocast): Max Err={max_err_fp16:.6f}, CosSim={cos_sim_fp16:.6f}")
        print(f"  First Token CPU:      {first_tok_cpu} ({repr(tokenizer.decode([first_tok_cpu]))})")
        print(f"  First Token GPU fp32: {first_tok_gpu_fp32} ({repr(tokenizer.decode([first_tok_gpu_fp32]))})")
        print(f"  First Token GPU fp16: {first_tok_gpu_fp16} ({repr(tokenizer.decode([first_tok_gpu_fp16]))})")
        print(f"  Match CPU == GPU fp32: {first_tok_cpu == first_tok_gpu_fp32}")
        print(f"  Match CPU == GPU fp16: {first_tok_cpu == first_tok_gpu_fp16}")

    # Greedy 32-token comparison across devices
    print("\n--- 32-Token Greedy Generation Comparison ---")
    greedy_runs = {}
    for dev, model, use_fp16 in [("cpu", model_cpu, False), ("gpu_fp32", model_gpu, False), ("gpu_fp16", model_gpu, True)]:
        tokens = tokenizer.encode(test_prompts[0])
        input_ids = torch.tensor([tokens], dtype=torch.long, device="cpu" if dev == "cpu" else "cuda")
        gen = []
        with torch.no_grad():
            for _ in range(32):
                if use_fp16:
                    with torch.amp.autocast('cuda', dtype=torch.float16):
                        out = model(input_ids)
                else:
                    out = model(input_ids)
                logits = out[0] if isinstance(out, tuple) else out
                next_tok = torch.argmax(logits[0, -1, :]).item()
                if next_tok in [1, 2]:
                    break
                gen.append(next_tok)
                input_ids = torch.cat([input_ids, torch.tensor([[next_tok]], device=input_ids.device)], dim=1)
        greedy_runs[dev] = {
            "tokens": gen,
            "text": tokenizer.decode(gen)
        }
        print(f"  {dev:8s}: {repr(greedy_runs[dev]['text'])}")

    out_file = OUT_DIR / "cpu_gpu_numerical_audit.json"
    out_file.write_text(json.dumps({
        "divergence_records": divergence_records,
        "greedy_runs": greedy_runs
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved CPU vs GPU Numerical Audit to: {out_file}")


if __name__ == "__main__":
    run_cpu_gpu_comparison()
