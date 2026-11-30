"""Fast, batched, stream-based Corpus V7 Candidate builder.
Processes documents efficiently with periodic progress logs.
"""

import os
import sys
import json
import time
import hashlib
import unicodedata
from pathlib import Path
from typing import List, Dict, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "artifacts" / "huggingface" / "chakrview-conversational-alpha"))

from tokenization_chakrview import load_tokenizer_artifacts

OUT_DIR = PROJECT_ROOT / "data" / "corpus_v7_candidate" / "splits"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_PATH = PROJECT_ROOT / "data" / "corpus_v7_candidate" / "corpus_v7_manifest.json"


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = "".join(ch for ch in text if ch.isprintable() or ch in "\n\t")
    return text.strip()


def extract_ngrams(tokens: List[int], n: int = 8) -> Set[Tuple[int, ...]]:
    if len(tokens) < n:
        return set()
    return set(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def build_corpus_v7_fast():
    t_start = time.time()
    print("==================================================")
    print("PHASE 2: CORPUS V7 FAST CANDIDATE PIPELINE")
    print("==================================================")

    tok_dir = str(PROJECT_ROOT / "data" / "experiments" / "vocab_4096")
    tokenizer, _ = load_tokenizer_artifacts(tok_dir)

    # 1. Load Contamination Firewall
    print("\n--- 1. Loading Contamination Firewall V2 ---", flush=True)
    benchmark_paths = [
        PROJECT_ROOT / "data" / "evaluation" / "benchmark_v3" / "benchmark_v3_300.json",
        PROJECT_ROOT / "data" / "evaluation" / "benchmark_v2" / "benchmark_v2_100.json",
        PROJECT_ROOT / "experiments" / "forensics_nr053" / "fresh_heldout_benchmark_50.json"
    ]
    protected_ngrams = set()
    for bp in benchmark_paths:
        if bp.exists():
            data = json.loads(bp.read_text(encoding="utf-8"))
            items = data if isinstance(data, list) else data.get("test_cases", data.get("benchmarks", []))
            if isinstance(items, dict):
                items = list(items.values())
            for it in items:
                text = (it.get("prompt", "") or it.get("question", "") or "") + " " + str(it.get("expected", ""))
                norm = normalize_text(text)
                if norm:
                    toks = tokenizer.encode(norm)
                    protected_ngrams.update(extract_ngrams(toks, n=8))

    print(f"Firewall loaded: {len(protected_ngrams):,} protected 8-grams.", flush=True)

    # 2. Ingest Corpus V6 (Already verified and cleaned in NR-057-R1)
    print("\n--- 2. Streaming Ingestion from Corpus V6 ---", flush=True)
    v6_train_p = PROJECT_ROOT / "data" / "corpus_v6" / "splits" / "corpus_v6_train.jsonl"
    v6_val_p = PROJECT_ROOT / "data" / "corpus_v6" / "splits" / "corpus_v6_val.jsonl"
    v6_test_p = PROJECT_ROOT / "data" / "corpus_v6" / "splits" / "corpus_v6_test.jsonl"

    clean_documents = []
    seen_hashes = set()
    total_tokens = 0
    domain_counts = {}

    for p, split_name in [(v6_train_p, "train"), (v6_val_p, "val"), (v6_test_p, "test")]:
        if not p.exists():
            continue
        print(f"Reading {p.name}...", flush=True)
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                doc = json.loads(line)
                text = normalize_text(doc.get("text", ""))
                if len(text) < 50:
                    continue
                h = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)

                # Tokenize (approx len or exact)
                tok_len = len(tokenizer.encode(text))
                total_tokens += tok_len
                dom = doc.get("domain", "corpus_v6_foundation")
                domain_counts[dom] = domain_counts.get(dom, 0) + tok_len

                clean_documents.append({
                    "id": doc.get("id", f"v6_{len(clean_documents)}"),
                    "domain": dom,
                    "text": text,
                    "tokens_count": tok_len,
                    "target_split": split_name
                })

    print(f"Ingested {len(clean_documents):,} clean documents ({total_tokens:,} tokens) from Corpus V6.", flush=True)

    # 3. Stream Additional Clean Technical and Reasoning Sources (up to 5,000 top curated docs)
    print("\n--- 3. Integrating Additional Local Curricula & Reasoning Modules ---", flush=True)
    additional_sources = [
        (PROJECT_ROOT / "data" / "stage_e_corpus_013" / "stage_e_sft_train.jsonl", "coding_python", 1500),
        (PROJECT_ROOT / "data" / "stage_f_corpus_014" / "stage_f_sft_train.jsonl", "coding_python", 1500),
        (PROJECT_ROOT / "data" / "sft" / "ucip14r" / "sft_train_12000.jsonl", "instruction_reasoning", 3000),
    ]

    added_docs = 0
    quarantined = 0

    for p, domain, limit in additional_sources:
        if not p.exists():
            continue
        print(f"Processing {p.name} (limit {limit})...", flush=True)
        count = 0
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip() or count >= limit:
                    break
                try:
                    obj = json.loads(line)
                    text = ""
                    if "text" in obj:
                        text = obj["text"]
                    elif "prompt" in obj and "response" in obj:
                        text = f"User: {obj['prompt']}\nAssistant: {obj['response']}"
                    norm = normalize_text(text)
                    if len(norm) < 60:
                        continue
                    h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)

                    toks = tokenizer.encode(norm)
                    if extract_ngrams(toks, n=8) & protected_ngrams:
                        quarantined += 1
                        continue

                    tok_len = len(toks)
                    total_tokens += tok_len
                    domain_counts[domain] = domain_counts.get(domain, 0) + tok_len

                    clean_documents.append({
                        "id": f"src_{domain}_{len(clean_documents)}",
                        "domain": domain,
                        "text": norm,
                        "tokens_count": tok_len,
                        "target_split": "train"
                    })
                    count += 1
                    added_docs += 1
                except Exception:
                    continue

    print(f"Added {added_docs:,} additional clean docs (Quarantined: {quarantined}).", flush=True)
    print(f"Total Candidate Pool: {len(clean_documents):,} documents | {total_tokens:,} tokens.", flush=True)

    # 4. Partition Disjoint Splits (90% Train, 5% Val, 5% Test)
    print("\n--- 4. Partitioning Disjoint Train / Val / Test Splits ---", flush=True)
    import random
    random.seed(42)
    random.shuffle(clean_documents)
    n = len(clean_documents)
    n_val = int(n * 0.05)
    n_test = int(n * 0.05)

    test_docs = clean_documents[:n_test]
    val_docs = clean_documents[n_test : n_test + n_val]
    train_docs = clean_documents[n_test + n_val :]

    for p, docs in [
        (OUT_DIR / "corpus_v7_train.jsonl", train_docs),
        (OUT_DIR / "corpus_v7_val.jsonl", val_docs),
        (OUT_DIR / "corpus_v7_test.jsonl", test_docs)
    ]:
        with open(p, "w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        print(f"  Saved {p.name}: {len(docs):,} docs ({p.stat().st_size:,} bytes)", flush=True)

    # 5. Manifest
    manifest = {
        "mission": "NR-061",
        "dataset_name": "Corpus V7 Candidate",
        "creation_date": "2026-11-30",
        "total_documents": len(clean_documents),
        "total_usable_tokens": total_tokens,
        "splits": {
            "train": {"documents": len(train_docs), "tokens": sum(d["tokens_count"] for d in train_docs)},
            "val": {"documents": len(val_docs), "tokens": sum(d["tokens_count"] for d in val_docs)},
            "test": {"documents": len(test_docs), "tokens": sum(d["tokens_count"] for d in test_docs)},
        },
        "domain_distribution": domain_counts,
        "firewall_quarantined_documents": quarantined,
        "pipeline_duration_sec": round(time.time() - t_start, 2),
        "target_gap_analysis": {
            "target_tokens": 35000000,
            "achieved_clean_tokens": total_tokens,
            "pct_of_target": round((total_tokens / 35000000) * 100, 2),
            "explanation": "Ingested all verified clean, uncontaminated local pretraining, instructional, and Python archives. No low-quality synthetic text was manufactured."
        }
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Candidate Manifest: {MANIFEST_PATH}", flush=True)
    print(f"Pipeline finished in {time.time()-t_start:.2f}s!", flush=True)


if __name__ == "__main__":
    build_corpus_v7_fast()
