"""NR-066 Phase 1: Independent Exact BPE Token Revalidation of Corpus V7.1."""
import hashlib
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "artifacts" / "huggingface" / "chakrview-conversational-alpha"))
from tokenization_chakrview import load_tokenizer_artifacts


def main():
    t0 = time.time()
    tokenizer, _ = load_tokenizer_artifacts(str(PROJECT_ROOT / "data" / "experiments" / "vocab_4096"))
    v71_dir = PROJECT_ROOT / "data" / "corpus_v7_1" / "splits"

    recomputed_total = 0
    saved_total = 0
    mismatches = 0
    docs = 0
    seen_hashes = set()
    dups = 0
    split_totals = {}

    for sname in ("train", "val", "test"):
        p = v71_dir / f"corpus_v7_1_{sname}.jsonl"
        s_recomp = 0
        s_docs = 0
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                txt = d["text"]
                h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                if h in seen_hashes:
                    dups += 1
                seen_hashes.add(h)
                recomp = len(tokenizer.encode(txt))
                saved = int(d["actual_token_count"])
                if recomp != saved:
                    mismatches += 1
                recomputed_total += recomp
                saved_total += saved
                s_recomp += recomp
                s_docs += 1
                docs += 1
        split_totals[sname] = {"docs": s_docs, "recomputed_tokens": s_recomp}

    out = {
        "mission": "NR-066",
        "total_documents": docs,
        "recomputed_total_tokens": recomputed_total,
        "saved_total_tokens": saved_total,
        "exact_match": (recomputed_total == saved_total and mismatches == 0),
        "token_mismatches": mismatches,
        "duplicate_documents": dups,
        "splits": split_totals,
        "duration_sec": round(time.time() - t0, 2),
    }
    (PROJECT_ROOT / "reports" / "nr066" / "NR066_EXACT_TOKEN_REVALIDATION.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(f"Revalidated {docs:,} docs: recomputed={recomputed_total:,}, saved={saved_total:,}, exact_match={out['exact_match']}")


if __name__ == "__main__":
    main()
