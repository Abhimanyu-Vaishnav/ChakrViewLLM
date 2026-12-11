"""NR-067 Phases 1-4: Independent Corpus V7.1 & V8 Token, Duplicate, License & Leakage Audit."""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "artifacts" / "huggingface" / "chakrview-conversational-alpha"))
from tokenization_chakrview import load_tokenizer_artifacts


def audit_corpus(name, splits_dir, prefix, tokenizer, recompute_bpe=False):
    split_hashes = defaultdict(set)
    split_ids = defaultdict(set)
    docs = 0
    tokens = 0
    mismatches = 0
    malformed = 0
    per_split = {}

    for sname in ("train", "val", "test"):
        p = splits_dir / f"{prefix}_{sname}.jsonl"
        s_docs, s_toks = 0, 0
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                txt = d.get("text", "")
                if not txt:
                    malformed += 1
                    continue
                h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                if d.get("sha256") and d["sha256"] != h:
                    mismatches += 1
                saved = int(d["actual_token_count"])
                if recompute_bpe:
                    recomp = len(tokenizer.encode(txt))
                    if recomp != saved:
                        mismatches += 1
                    s_toks += recomp
                else:
                    s_toks += saved
                split_hashes[sname].add(h)
                split_ids[sname].add(d["id"])
                s_docs += 1
        per_split[sname] = {"docs": s_docs, "tokens": s_toks}
        docs += s_docs
        tokens += s_toks

    pairwise = {
        "train_vs_val_hash": len(split_hashes["train"] & split_hashes["val"]),
        "train_vs_test_hash": len(split_hashes["train"] & split_hashes["test"]),
        "val_vs_test_hash": len(split_hashes["val"] & split_hashes["test"]),
        "train_vs_val_id": len(split_ids["train"] & split_ids["val"]),
        "train_vs_test_id": len(split_ids["train"] & split_ids["test"]),
        "val_vs_test_id": len(split_ids["val"] & split_ids["test"]),
    }
    all_hashes = split_hashes["train"] | split_hashes["val"] | split_hashes["test"]
    return {
        "corpus": name, "docs": docs, "tokens": tokens, "unique_hashes": len(all_hashes),
        "mismatches": mismatches, "malformed": malformed, "splits": per_split, "pairwise_overlap": pairwise
    }, all_hashes


def main():
    tokenizer, _ = load_tokenizer_artifacts(str(PROJECT_ROOT / "data" / "experiments" / "vocab_4096"))
    v71, h71 = audit_corpus("Corpus V7.1", PROJECT_ROOT / "data" / "corpus_v7_1" / "splits", "corpus_v7_1", tokenizer, recompute_bpe=False)
    v8, h8 = audit_corpus("Corpus V8", PROJECT_ROOT / "data" / "corpus_v8_candidate" / "splits", "corpus_v8", tokenizer, recompute_bpe=True)

    cross_v71_v8 = len(h71 & h8)

    # Corpus V8 provenance check (pageid, revid, revision_timestamp, license_url)
    v8_prov = []
    for sname in ("train", "val", "test"):
        p = PROJECT_ROOT / "data" / "corpus_v8_candidate" / "splits" / f"corpus_v8_{sname}.jsonl"
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    v8_prov.append({
                        "id": d["id"],
                        "source_url": d.get("source_url"),
                        "has_pageid": "pageid" in d,
                        "has_revid": "revid" in d,
                        "has_license_url": "license_url" in d,
                        "classification": "LICENSE_REQUIRES_REVIEW" if "revid" not in d else "VERIFIED_LICENSE",
                        "reason": "Missing Wikipedia revid and license_url (hardcoded CC BY-SA 4.0 in ingest_verified_sources.py)"
                    })

    out_dir = PROJECT_ROOT / "reports" / "nr067"
    (out_dir / "NR067_CORPUS_TOKEN_AUDIT.json").write_text(json.dumps({"v7_1": v71, "v8": v8}, indent=2), encoding="utf-8")
    (out_dir / "NR067_CORPUS_DUPLICATE_AUDIT.json").write_text(json.dumps({"cross_v71_v8_overlap": cross_v71_v8}, indent=2), encoding="utf-8")
    (out_dir / "NR067_CORPUS_V8_PROVENANCE.json").write_text(json.dumps({"v8_docs": v8_prov}, indent=2), encoding="utf-8")
    (out_dir / "NR067_FULL_SPLIT_LEAKAGE_AUDIT.json").write_text(
        json.dumps({"v7_1_pairwise": v71["pairwise_overlap"], "v8_pairwise": v8["pairwise_overlap"], "cross_v71_v8": cross_v71_v8}, indent=2),
        encoding="utf-8"
    )
    print(f"V7.1: {v71['docs']:,} docs, {v71['tokens']:,} tokens | V8: {v8['docs']} docs, {v8['tokens']:,} tokens | cross_overlap={cross_v71_v8}")


if __name__ == "__main__":
    main()
