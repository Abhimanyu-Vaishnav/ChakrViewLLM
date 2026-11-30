"""NR-068 Modular Production Audit Pipeline (Corpus, License, SFT V5)."""
import hashlib
import json
import ssl
import sys
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "artifacts" / "huggingface" / "chakrview-conversational-alpha"))
from tokenization_chakrview import load_tokenizer_artifacts


def audit_corpus_dir(name, splits_dir: Path, prefix: str, tokenizer):
    """Independently recompute BPE tokens, SHA-256, duplicates, malformed records, and pairwise overlaps."""
    split_hashes = defaultdict(set)
    split_ids = defaultdict(set)
    docs = 0
    tokens = 0
    token_mismatches = 0
    hash_mismatches = 0
    malformed = 0
    dup_ids = 0
    seen_ids = set()
    per_split = {}

    for sname in ("train", "val", "test"):
        p = splits_dir / f"{prefix}_{sname}.jsonl"
        s_docs, s_toks = 0, 0
        if not p.exists():
            per_split[sname] = {"docs": 0, "tokens": 0}
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    malformed += 1
                    continue
                txt = d.get("text", "")
                doc_id = d.get("id")
                if not txt or not doc_id or "actual_token_count" not in d:
                    malformed += 1
                    continue
                if doc_id in seen_ids:
                    dup_ids += 1
                seen_ids.add(doc_id)
                h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                if d.get("sha256") and d["sha256"] != h:
                    hash_mismatches += 1
                recomp = len(tokenizer.encode(txt))
                if recomp != int(d["actual_token_count"]):
                    token_mismatches += 1
                split_hashes[sname].add(h)
                split_ids[sname].add(doc_id)
                s_toks += recomp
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
        "corpus": name,
        "docs": docs,
        "tokens": tokens,
        "unique_hashes": len(all_hashes),
        "token_mismatches": token_mismatches,
        "hash_mismatches": hash_mismatches,
        "malformed": malformed,
        "duplicate_ids": dup_ids,
        "splits": per_split,
        "pairwise_overlap": pairwise,
    }, all_hashes


def classify_license_evidence(doc: dict) -> dict:
    """Strict evidence-chain license classifier."""
    required = ["source_url", "license_url", "license_identifier", "attribution_text", "retrieval_timestamp"]
    missing = [k for k in required if not doc.get(k)]
    has_identity = bool(doc.get("pageid") or doc.get("document_id") or doc.get("id"))
    has_rev = bool(doc.get("revid") or doc.get("source_version"))
    if missing or not has_identity or not has_rev:
        return {
            "classification": "LICENSE_REQUIRES_REVIEW",
            "reason": f"Missing evidence fields: {missing}, has_identity={has_identity}, has_rev={has_rev}",
        }
    if doc["license_identifier"] in ("CC BY-SA 4.0", "CC0-1.0", "PSF-2.0"):
        return {"classification": "VERIFIED_LICENSE", "reason": "Complete evidence chain"}
    return {"classification": "UNKNOWN_PROVENANCE", "reason": "Unrecognized license identifier"}


def audit_sft_dataset(splits_dir: Path, prefix: str) -> dict:
    """Deep structural & pairwise leakage audit of SFT dataset."""
    split_hashes = defaultdict(set)
    split_ids = defaultdict(set)
    split_families = defaultdict(set)
    split_roots = defaultdict(set)
    role_errors = 0
    empty_errors = 0
    malformed = 0
    total = 0
    langs = Counter()
    cats = Counter()

    for sname in ("train", "val", "test"):
        p = splits_dir / f"{prefix}_{sname}.jsonl"
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    malformed += 1
                    continue
                total += 1
                turns = d.get("turns")
                if not isinstance(turns, list) or len(turns) < 2:
                    malformed += 1
                    continue
                # Strict alternating user/assistant check
                valid_roles = all(
                    t.get("role") == ("user" if idx % 2 == 0 else "assistant")
                    for idx, t in enumerate(turns)
                )
                if not valid_roles:
                    role_errors += 1
                if any(not isinstance(t.get("content"), str) or not t["content"].strip() for t in turns):
                    empty_errors += 1
                langs[d.get("language", "unknown")] += 1
                cats[d.get("turn_category", "unknown")] += 1
                split_ids[sname].add(d.get("id", ""))
                split_families[sname].add(d.get("family_id", ""))
                split_roots[sname].add(turns[0].get("content", "").strip().lower())
                split_hashes[sname].add(hashlib.sha256(json.dumps(turns, ensure_ascii=False).encode("utf-8")).hexdigest())

    pairwise = {
        "train_vs_val_hash": len(split_hashes["train"] & split_hashes["val"]),
        "train_vs_test_hash": len(split_hashes["train"] & split_hashes["test"]),
        "val_vs_test_hash": len(split_hashes["val"] & split_hashes["test"]),
        "train_vs_val_family": len(split_families["train"] & split_families["val"]),
        "train_vs_test_family": len(split_families["train"] & split_families["test"]),
        "val_vs_test_family": len(split_families["val"] & split_families["test"]),
        "train_vs_val_root": len(split_roots["train"] & split_roots["val"]),
        "train_vs_test_root": len(split_roots["train"] & split_roots["test"]),
        "val_vs_test_root": len(split_roots["val"] & split_roots["test"]),
    }
    return {
        "total_records": total,
        "malformed": malformed,
        "role_errors": role_errors,
        "empty_errors": empty_errors,
        "languages": dict(langs),
        "turn_categories": dict(cats),
        "genuine_multiturn_count": total - cats.get("genuine_single_turn", 0),
        "pairwise_leakage": pairwise,
    }


def repair_v8_wikipedia_provenance():
    ctx = ssl.create_default_context()
    v8_dir = PROJECT_ROOT / "data" / "corpus_v8_candidate" / "splits"
    repaired = []
    for sname in ("train", "val", "test"):
        p = v8_dir / f"corpus_v8_{sname}.jsonl"
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                lang = d.get("language", "en")
                title = d.get("source_url", "").split("/wiki/")[-1]
                api_url = f"https://{lang}.wikipedia.org/w/api.php?action=query&prop=info|revisions&inprop=url&rvprop=ids|timestamp&titles={title}&format=json"
                req = urllib.request.Request(api_url, headers={"User-Agent": "ChakrViewResearch/1.0 (NR-068)"})
                meta = {"id": d["id"], "source_url": d.get("source_url"), "license_url": "https://creativecommons.org/licenses/by-sa/4.0/"}
                try:
                    with urllib.request.urlopen(req, context=ctx, timeout=6) as r:
                        data = json.loads(r.read())
                        for pid, pinfo in data.get("query", {}).get("pages", {}).items():
                            revs = pinfo.get("revisions", [{}])
                            meta.update({
                                "pageid": pinfo.get("pageid"),
                                "canonicalurl": pinfo.get("canonicalurl"),
                                "revid": revs[0].get("revid"),
                                "revision_timestamp": revs[0].get("timestamp"),
                                "license_identifier": "CC BY-SA 4.0",
                                "attribution_text": d.get("attribution_text"),
                                "retrieval_timestamp": d.get("retrieval_timestamp"),
                            })
                except Exception as e:
                    meta["error"] = str(e)
                meta["license_check"] = classify_license_evidence(meta)
                repaired.append(meta)
    (PROJECT_ROOT / "reports" / "nr068" / "NR068_V8_PROVENANCE_REPAIR.json").write_text(
        json.dumps({"v8_repaired": repaired}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"V8 Provenance Repaired: {len(repaired)} docs")


if __name__ == "__main__":
    tok, _ = load_tokenizer_artifacts(str(PROJECT_ROOT / "data" / "experiments" / "vocab_4096"))
    v8_res, _ = audit_corpus_dir("Corpus V8", PROJECT_ROOT / "data" / "corpus_v8_candidate" / "splits", "corpus_v8", tok)
    sft_res = audit_sft_dataset(PROJECT_ROOT / "data" / "sft" / "sft_v5_candidate" / "splits", "sft_v5")
    (PROJECT_ROOT / "reports" / "nr068" / "NR068_SFT_DEEP_AUDIT.json").write_text(json.dumps(sft_res, indent=2), encoding="utf-8")
    (PROJECT_ROOT / "reports" / "nr068" / "NR068_CORPUS_REVALIDATION.json").write_text(json.dumps({"v8": v8_res}, indent=2), encoding="utf-8")
    repair_v8_wikipedia_provenance()
    print("V8 Revalidated:", v8_res["docs"], "docs,", v8_res["tokens"], "tokens, mismatches=", v8_res["token_mismatches"])
    print("SFT V5 Deep Audit:", sft_res["total_records"], "records, role_errors=", sft_res["role_errors"], "empty=", sft_res["empty_errors"])
