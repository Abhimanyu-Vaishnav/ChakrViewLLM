"""NR-065 Phase 3: Independent Corpus V7.1 Token, Split, Contamination & Provenance Audit."""
import json
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def main():
    v71_dir = PROJECT_ROOT / "data" / "corpus_v7_1"
    manifest = json.loads((v71_dir / "corpus_v7_1_manifest.json").read_text(encoding="utf-8"))

    split_hashes = defaultdict(set)
    split_ids = defaultdict(set)
    split_tokens = {}
    split_docs = {}
    total_tokens = 0
    total_docs = 0

    for sname in ("train", "val", "test"):
        p = v71_dir / "splits" / f"corpus_v7_1_{sname}.jsonl"
        toks = 0
        docs = 0
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                docs += 1
                toks += int(d["actual_token_count"])
                split_hashes[sname].add(d["sha256"])
                split_ids[sname].add(d["id"])
        split_tokens[sname] = toks
        split_docs[sname] = docs
        total_tokens += toks
        total_docs += docs

    cross_split_hash_overlap = (
        len(split_hashes["train"] & split_hashes["val"])
        + len(split_hashes["train"] & split_hashes["test"])
        + len(split_hashes["val"] & split_hashes["test"])
    )

    # Provenance classification from source_manifest.jsonl
    prov_counts = Counter()
    prov_tokens = Counter()
    src_manifest = PROJECT_ROOT / "data" / "corpus_v7_expanded" / "source_manifest.jsonl"
    if src_manifest.exists():
        with open(src_manifest, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                lic = r.get("license_identifier", "")
                if lic in ("CC BY-SA 4.0", "CC0-1.0", "PSF-2.0"):
                    cat = "VERIFIED_LICENSE"
                elif "/" in lic or "curated" in lic.lower():
                    cat = "LICENSE_REQUIRES_REVIEW"
                else:
                    cat = "UNKNOWN_PROVENANCE"
                prov_counts[cat] += 1
                prov_tokens[cat] += int(r.get("token_count", 0))

    audit = {
        "mission": "NR-065",
        "manifest_total_tokens": manifest["total_actual_tokens"],
        "recomputed_total_tokens": total_tokens,
        "manifest_matches_recomputed": (manifest["total_actual_tokens"] == total_tokens),
        "total_documents": total_docs,
        "splits": {k: {"docs": split_docs[k], "tokens": split_tokens[k]} for k in ("train", "val", "test")},
        "cross_split_hash_overlap": cross_split_hash_overlap,
        "provenance_classification_docs": dict(prov_counts),
        "provenance_classification_tokens": dict(prov_tokens),
    }
    (PROJECT_ROOT / "reports" / "nr065" / "NR065_CORPUS_EXACT_TOKEN_AUDIT.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(f"Verified Corpus V7.1: {total_docs:,} docs, {total_tokens:,} exact tokens | match={audit['manifest_matches_recomputed']} | overlap={cross_split_hash_overlap}")
    print("Provenance docs:", dict(prov_counts))


if __name__ == "__main__":
    main()
