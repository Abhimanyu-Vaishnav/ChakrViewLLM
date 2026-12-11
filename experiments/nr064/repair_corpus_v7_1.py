"""NR-064 Phase 5: Corpus V7.1 Exact BPE Token Accounting & Provenance Repair."""
import hashlib
import json
import random
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "artifacts" / "huggingface" / "chakrview-conversational-alpha"))
from tokenization_chakrview import load_tokenizer_artifacts

OUT_DIR = PROJECT_ROOT / "data" / "corpus_v7_1"
SPLITS_DIR = OUT_DIR / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return "".join(ch for ch in text if ch.isprintable() or ch in "\n\t").strip()


def load_protected_strings():
    paths = [
        PROJECT_ROOT / "data" / "evaluation" / "benchmark_v3" / "benchmark_v3_300.json",
        PROJECT_ROOT / "data" / "evaluation" / "benchmark_v2" / "benchmark_v2_100.json",
        PROJECT_ROOT / "experiments" / "forensics_nr053" / "fresh_heldout_benchmark_50.json",
        PROJECT_ROOT / "data" / "reasoning_curriculum" / "nr063" / "eval_14tracks_independent.jsonl",
    ]
    protected = set()
    for p in paths:
        if not p.exists():
            continue
        if p.suffix == ".jsonl":
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    it = json.loads(line)
                    for k in ("prompt", "question", "expected"):
                        v = normalize_text(str(it.get(k, "")))
                        if len(v) > 20:
                            protected.add(v.lower())
        else:
            data = json.loads(p.read_text(encoding="utf-8"))
            items = data if isinstance(data, list) else data.get("test_cases", data.get("benchmarks", []))
            if isinstance(items, dict):
                items = list(items.values())
            for it in items:
                for k in ("prompt", "question", "expected", "expected_answer"):
                    v = normalize_text(str(it.get(k, "")))
                    if len(v) > 20:
                        protected.add(v.lower())
    return protected


def main():
    t0 = time.time()
    ts = datetime.now(timezone.utc).isoformat()
    tok_dir = PROJECT_ROOT / "data" / "experiments" / "vocab_4096"
    tokenizer, _ = load_tokenizer_artifacts(str(tok_dir))
    vocab_sha = hashlib.sha256((tok_dir / "vocab.json").read_bytes()).hexdigest()
    protected = load_protected_strings()

    seen_hashes = set()
    docs = []
    quarantined = 0
    domain_stats = {}
    lang_stats = {}

    # Read from Corpus V7 Expanded splits and recompute EXACT token counts
    for sp in ["corpus_v7_expanded_train.jsonl", "corpus_v7_expanded_val.jsonl", "corpus_v7_expanded_test.jsonl"]:
        p = PROJECT_ROOT / "data" / "corpus_v7_expanded" / "splits" / sp
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                norm = normalize_text(d.get("text", ""))
                if len(norm) < 60:
                    quarantined += 1
                    continue
                h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
                if h in seen_hashes:
                    quarantined += 1
                    continue
                low = norm.lower()
                if any(ps in low for ps in protected):
                    quarantined += 1
                    continue
                seen_hashes.add(h)
                # EXACT canonical BPE token count (zero estimation)
                exact_tokens = len(tokenizer.encode(norm))
                dom = d.get("domain", "general")
                lang = d.get("language", "en")
                docs.append({
                    "id": d.get("id", f"v71_{len(docs)}"),
                    "domain": dom,
                    "language": lang,
                    "text": norm,
                    "actual_token_count": exact_tokens,
                    "sha256": h,
                })
                domain_stats[dom] = domain_stats.get(dom, {"docs": 0, "tokens": 0})
                domain_stats[dom]["docs"] += 1
                domain_stats[dom]["tokens"] += exact_tokens
                lang_stats[lang] = lang_stats.get(lang, {"docs": 0, "tokens": 0})
                lang_stats[lang]["docs"] += 1
                lang_stats[lang]["tokens"] += exact_tokens

    random.seed(42)
    random.shuffle(docs)
    n = len(docs)
    n_val, n_test = int(n * 0.05), int(n * 0.05)
    splits = {"test": docs[:n_test], "val": docs[n_test:n_test + n_val], "train": docs[n_test + n_val:]}
    for sname, sdocs in splits.items():
        with open(SPLITS_DIR / f"corpus_v7_1_{sname}.jsonl", "w", encoding="utf-8") as f:
            for d in sdocs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    total_actual = sum(d["actual_token_count"] for d in docs)
    manifest = {
        "mission": "NR-064",
        "dataset_name": "Corpus V7.1 Repaired",
        "creation_timestamp": ts,
        "tokenizer_vocab_sha256": vocab_sha,
        "total_documents": len(docs),
        "total_actual_tokens": total_actual,
        "quarantined_count": quarantined,
        "splits": {k: {"documents": len(v), "actual_tokens": sum(d["actual_token_count"] for d in v)} for k, v in splits.items()},
        "domain_distribution": domain_stats,
        "language_distribution": lang_stats,
        "duration_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "corpus_v7_1_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (PROJECT_ROOT / "reports" / "nr064" / "NR064_CORPUS_V7_1_TOKEN_AUDIT.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Corpus V7.1 Repaired in {time.time()-t0:.2f}s | Exact actual_tokens={total_actual:,} | Quarantined={quarantined}")


if __name__ == "__main__":
    main()
