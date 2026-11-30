"""NR-059 Phase 1 & 2: Comprehensive Benchmark Execution & Decoding Parameter Sweep.

Executes:
1. Deterministic Greedy decoding across all 120 prompts on CPU and GPU.
2. Sampling-based decoding (temperature=0.7, top_k=40, top_p=0.9, rep_penalty=1.15) on CPU and GPU.
3. Controlled decoding parameter sweep on 12 representative prompts across:
   - Temperature: 0.0, 0.2, 0.5, 0.7, 1.0, 1.5
   - Repetition penalty: 1.0, 1.1, 1.2, 1.3, 1.5, 2.0
   - Top-k: 0, 10, 40, 100
   - Top-p: 0.5, 0.8, 0.9, 0.95, 1.0
   - Max new tokens: 16, 32, 64, 128
   - Attention mask / Prompt format variants
"""

import sys
import os
import json
import time
import torch
from pathlib import Path

# Set up paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "artifacts" / "huggingface" / "chakrview-conversational-alpha"))

from inference import ChakrViewGenerator
from tokenization_chakrview import load_tokenizer_artifacts

CHECKPOINT_PATH = str(PROJECT_ROOT / "experiments" / "cv24h_release" / "chakr_38m_conversational_sft.pt")
TOKENIZER_DIR = str(PROJECT_ROOT / "data" / "experiments" / "vocab_4096")
PROMPTS_FILE = PROJECT_ROOT / "experiments" / "nr059_conversational_analysis" / "benchmark_120_prompts.json"
OUT_DIR = PROJECT_ROOT / "experiments" / "nr059_conversational_analysis"


def run_benchmark(device_str: str, mode: str, temperature: float = 0.0, rep_penalty: float = 1.0, seed: int = 42):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print(f"\n==========================================")
    print(f"RUNNING BENCHMARK: device={device_str}, mode={mode}, temp={temperature}, rep_pen={rep_penalty}")
    print(f"==========================================")

    generator = ChakrViewGenerator(checkpoint_path=CHECKPOINT_PATH, tokenizer_path=TOKENIZER_DIR, device=device_str)
    prompts = json.loads(PROMPTS_FILE.read_text(encoding="utf-8"))

    results = []
    start_time = time.time()

    for idx, p in enumerate(prompts):
        t0 = time.time()
        # Decode
        if mode == "greedy":
            resp, meta = generator.generate(
                p["prompt"],
                max_new_tokens=48,
                temperature=0.0,
                top_k=0,
                top_p=1.0,
                repetition_penalty=1.0
            )
        else: # sampling
            resp, meta = generator.generate(
                p["prompt"],
                max_new_tokens=48,
                temperature=temperature,
                top_k=40,
                top_p=0.9,
                repetition_penalty=rep_penalty
            )
        elapsed = time.time() - t0

        results.append({
            "id": p["id"],
            "category": p["cat"],
            "prompt": p["prompt"],
            "response": resp,
            "metadata": meta,
            "latency_sec": round(elapsed, 4)
        })

        if (idx + 1) % 30 == 0 or (idx + 1) == len(prompts):
            print(f"  Processed {idx + 1}/{len(prompts)} prompts...")

    total_time = time.time() - start_time
    print(f"Completed in {total_time:.2f}s (Avg {total_time / len(prompts):.3f}s per prompt)")

    out_file = OUT_DIR / f"benchmark_{mode}_{device_str}.json"
    out_file.write_text(json.dumps({
        "device": device_str,
        "mode": mode,
        "seed": seed,
        "total_prompts": len(prompts),
        "total_time_sec": round(total_time, 2),
        "results": results
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out_file}")
    return results


def run_decoding_parameter_sweep(device_str: str = "cpu"):
    print(f"\n==========================================")
    print(f"RUNNING DECODING PARAMETER SWEEP ON: {device_str}")
    print(f"==========================================")

    generator = ChakrViewGenerator(checkpoint_path=CHECKPOINT_PATH, tokenizer_path=TOKENIZER_DIR, device=device_str)
    prompts = json.loads(PROMPTS_FILE.read_text(encoding="utf-8"))
    # Select 1 prompt per category (12 total)
    sample_prompts = [p for p in prompts if p["id"].endswith("01")]
    assert len(sample_prompts) == 12

    sweep_results = []

    # 1. Temperature variations
    for temp in [0.0, 0.2, 0.5, 0.7, 1.0, 1.5]:
        for p in sample_prompts:
            resp, meta = generator.generate(p["prompt"], max_new_tokens=32, temperature=temp, repetition_penalty=1.0)
            sweep_results.append({
                "var_type": "temperature",
                "var_value": temp,
                "prompt_id": p["id"],
                "category": p["cat"],
                "prompt": p["prompt"],
                "response": resp,
                "meta": meta
            })

    # 2. Repetition penalty variations (at temp=0.7)
    for rep_pen in [1.0, 1.1, 1.2, 1.3, 1.5, 2.0]:
        for p in sample_prompts:
            resp, meta = generator.generate(p["prompt"], max_new_tokens=32, temperature=0.7, repetition_penalty=rep_pen)
            sweep_results.append({
                "var_type": "repetition_penalty",
                "var_value": rep_pen,
                "prompt_id": p["id"],
                "category": p["cat"],
                "prompt": p["prompt"],
                "response": resp,
                "meta": meta
            })

    # 3. Top-k variations (at temp=0.7, rep_pen=1.15)
    for top_k in [1, 10, 40, 100]:
        for p in sample_prompts:
            resp, meta = generator.generate(p["prompt"], max_new_tokens=32, temperature=0.7, top_k=top_k, repetition_penalty=1.15)
            sweep_results.append({
                "var_type": "top_k",
                "var_value": top_k,
                "prompt_id": p["id"],
                "category": p["cat"],
                "prompt": p["prompt"],
                "response": resp,
                "meta": meta
            })

    # 4. Top-p variations (at temp=0.7, top_k=0, rep_pen=1.15)
    for top_p in [0.5, 0.8, 0.9, 0.95, 1.0]:
        for p in sample_prompts:
            resp, meta = generator.generate(p["prompt"], max_new_tokens=32, temperature=0.7, top_k=0, top_p=top_p, repetition_penalty=1.15)
            sweep_results.append({
                "var_type": "top_p",
                "var_value": top_p,
                "prompt_id": p["id"],
                "category": p["cat"],
                "prompt": p["prompt"],
                "response": resp,
                "meta": meta
            })

    out_file = OUT_DIR / "decoding_parameter_sweep.json"
    out_file.write_text(json.dumps(sweep_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved decoding parameter sweep ({len(sweep_results)} configurations) to: {out_file}")


if __name__ == "__main__":
    # Run Greedy on CPU and GPU
    run_benchmark(device_str="cpu", mode="greedy")
    if torch.cuda.is_available():
        run_benchmark(device_str="cuda", mode="greedy")
        run_benchmark(device_str="cuda", mode="sampling", temperature=0.7, rep_penalty=1.15)
    else:
        run_benchmark(device_str="cpu", mode="sampling", temperature=0.7, rep_penalty=1.15)

    # Run parameter sweep
    run_decoding_parameter_sweep(device_str="cpu")
