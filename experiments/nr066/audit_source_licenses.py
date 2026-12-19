"""NR-066 Phase 2: Source-Level License Forensics on Corpus V7.1."""
import json
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def main():
    src_manifest = PROJECT_ROOT / "data" / "corpus_v7_expanded" / "source_manifest.jsonl"
    classifications = Counter()
    class_tokens = Counter()
    eligible_docs = []

    if src_manifest.exists():
        with open(src_manifest, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                lic = r.get("license_identifier", "")
                if lic in ("CC BY-SA 4.0", "CC0-1.0", "PSF-2.0"):
                    cat = "VERIFIED_LICENSE"
                    eligible_docs.append({
                        "document_id": r["document_id"],
                        "source_name": r["source_name"],
                        "source_url": r["source_url"],
                        "license_identifier": lic,
                        "attribution_text": r.get("attribution_text", ""),
                        "token_count": r.get("token_count", 0),
                    })
                elif "/" in lic or "curated" in lic.lower():
                    cat = "LICENSE_REQUIRES_REVIEW"
                else:
                    cat = "UNKNOWN_PROVENANCE"
                classifications[cat] += 1
                class_tokens[cat] += int(r.get("token_count", 0))

    out = {
        "mission": "NR-066",
        "classifications_docs": dict(classifications),
        "classifications_tokens": dict(class_tokens),
        "eligible_docs_count": len(eligible_docs),
        "eligible_docs_sample": eligible_docs[:10],
    }
    (PROJECT_ROOT / "reports" / "nr066" / "NR066_LICENSE_ELIGIBLE_CORPUS.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("License Forensics:", dict(classifications), "| Tokens:", dict(class_tokens))


if __name__ == "__main__":
    main()
