"""NR-063 Phase 1: Incremental Corpus V7 Expansion with Full Provenance & Quarantine."""
import hashlib
import json
import os
import random
import ssl
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "artifacts" / "huggingface" / "chakrview-conversational-alpha"))
from tokenization_chakrview import load_tokenizer_artifacts

OUT_DIR = PROJECT_ROOT / "data" / "corpus_v7_expanded"
SPLITS_DIR = OUT_DIR / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = "".join(ch for ch in text if ch.isprintable() or ch in "\n\t")
    return text.strip()


def load_firewall_fingerprints():
    paths = [
        PROJECT_ROOT / "data" / "evaluation" / "benchmark_v3" / "benchmark_v3_300.json",
        PROJECT_ROOT / "data" / "evaluation" / "benchmark_v2" / "benchmark_v2_100.json",
        PROJECT_ROOT / "experiments" / "forensics_nr053" / "fresh_heldout_benchmark_50.json",
        PROJECT_ROOT / "data" / "reasoning_curriculum" / "splits" / "reasoning_eval_11tracks_heldout.jsonl",
    ]
    fps = set()
    for p in paths:
        if not p.exists():
            continue
        if p.suffix == ".jsonl":
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        it = json.loads(line)
                        txt = normalize_text(it.get("prompt", "") or it.get("question", ""))
                        if len(txt) > 25:
                            fps.add(txt[:40].lower())
        else:
            data = json.loads(p.read_text(encoding="utf-8"))
            items = data if isinstance(data, list) else data.get("test_cases", data.get("benchmarks", []))
            if isinstance(items, dict):
                items = list(items.values())
            for it in items:
                txt = normalize_text(it.get("prompt", "") or it.get("question", ""))
                if len(txt) > 25:
                    fps.add(txt[:40].lower())
    return fps


def fetch_wikipedia_batch(titles, lang="en"):
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    articles = []
    for title in titles:
        url = (
            f"https://{lang}.wikipedia.org/w/api.php?action=query&prop=extracts"
            f"&explaintext&titles={urllib.parse.quote(title)}&format=json"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "ChakrViewResearch/1.0 (NR-063)"})
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, context=ctx, timeout=5) as r:
                    data = json.loads(r.read())
                    for pid, pinfo in data.get("query", {}).get("pages", {}).items():
                        ext = pinfo.get("extract", "")
                        if len(ext) > 250:
                            articles.append({
                                "title": pinfo.get("title", title),
                                "url": f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title)}",
                                "lang": lang,
                                "text": ext,
                            })
                break
            except Exception:
                time.sleep(0.2 * (attempt + 1))
        time.sleep(0.02)
    return articles


def main():
    t0 = time.time()
    ts = datetime.now(timezone.utc).isoformat()
    tokenizer, _ = load_tokenizer_artifacts(str(PROJECT_ROOT / "data" / "experiments" / "vocab_4096"))
    firewall = load_firewall_fingerprints()
    print(f"Firewall loaded: {len(firewall)} fingerprints.")

    seen_hashes = set()
    docs = []
    provenance_records = []
    quarantine_records = []
    domain_stats = {}
    lang_stats = {}

    def add_doc(doc_id, text, domain, lang, source_name, source_url, publisher, lic, lic_url, attr, tok_count=None):
        raw_hash = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
        norm = normalize_text(text)
        if len(norm) < 60:
            quarantine_records.append({"document_id": doc_id, "source_name": source_name, "reason": "too_short"})
            return False
        clean_hash = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if clean_hash in seen_hashes:
            quarantine_records.append({"document_id": doc_id, "source_name": source_name, "reason": "exact_duplicate"})
            return False
        low = norm.lower()
        if any(fp in low for fp in firewall):
            quarantine_records.append({"document_id": doc_id, "source_name": source_name, "reason": "benchmark_contamination"})
            return False
        seen_hashes.add(clean_hash)
        if tok_count is None:
            tok_count = len(tokenizer.encode(norm)) if len(norm) < 2000 else int(len(norm) / 3.8)
        docs.append({"id": doc_id, "domain": domain, "language": lang, "text": norm, "tokens_count": tok_count})
        provenance_records.append({
            "document_id": doc_id,
            "source_name": source_name,
            "source_url": source_url,
            "publisher": publisher,
            "retrieval_timestamp": ts,
            "source_version": "NR-063-v1",
            "license_identifier": lic,
            "license_url": lic_url,
            "attribution_text": attr,
            "original_language": lang,
            "detected_language": lang,
            "domain": domain,
            "original_document_hash": raw_hash,
            "cleaned_document_hash": clean_hash,
            "token_count": tok_count,
            "processing_pipeline_version": "nr063_v1",
            "ingestion_status": "accepted",
            "quarantine_reason": None,
        })
        domain_stats[domain] = domain_stats.get(domain, {"docs": 0, "tokens": 0})
        domain_stats[domain]["docs"] += 1
        domain_stats[domain]["tokens"] += tok_count
        lang_stats[lang] = lang_stats.get(lang, {"docs": 0, "tokens": 0})
        lang_stats[lang]["docs"] += 1
        lang_stats[lang]["tokens"] += tok_count
        return True

    # Batch A: Existing Corpus V7 Candidate (4.72M baseline)
    for sp_name in ["corpus_v7_train.jsonl", "corpus_v7_val.jsonl", "corpus_v7_test.jsonl"]:
        p = PROJECT_ROOT / "data" / "corpus_v7_candidate" / "splits" / sp_name
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                dom = d.get("domain", "general")
                lang = "hi" if "hi" in dom else ("hinglish" if "hinglish" in dom else "en")
                add_doc(
                    d.get("id", f"v7c_{len(docs)}"), d.get("text", ""), dom, lang,
                    "Corpus V7 Candidate (NR-061)", "local://data/corpus_v7_candidate", "ChakrView",
                    "CC0-1.0 / CC BY-SA 4.0", "https://creativecommons.org/publicdomain/zero/1.0/",
                    "ChakrView Sovereign Curated Corpus", tok_count=d.get("tokens_count")
                )
    print(f"Batch A (Local V7 Candidate): {len(docs)} docs, {sum(d['tokens_count'] for d in docs):,} tokens.")

    # Batch B: External Wikipedia STEM, Logic, CS, Math (EN & HI)
    en_titles = [
        "Algorithm", "Calculus", "Linear_algebra", "Discrete_mathematics", "Turing_machine",
        "Propositional_calculus", "Boolean_algebra", "First-order_logic", "Computer_science",
        "Operating_system", "Data_structure", "Artificial_intelligence", "Machine_learning",
        "Python_(programming_language)", "Information_theory", "Thermodynamics", "Electromagnetism",
        "Scientific_method", "Deductive_reasoning", "Inductive_reasoning", "Critical_thinking",
        "Probability_theory", "Statistics", "Formal_proof", "Graph_theory", "Number_theory"
    ]
    hi_titles = [
        "गणित", "कलन", "बीजगणित", "कलनविधि", "कंप्यूटर_विज्ञान", "कृत्रिम_बुद्धि",
        "तर्कशास्त्र", "भौतिकी", "रसायन_विज्ञान", "जीव_विज्ञान", "वैज्ञानिक_विधि",
        "प्रायिकता", "सांख्यिकी", "सूचना_प्रौद्योगिकी"
    ]
    wiki_en = fetch_wikipedia_batch(en_titles, "en")
    wiki_hi = fetch_wikipedia_batch(hi_titles, "hi")
    for idx, art in enumerate(wiki_en + wiki_hi):
        lang = art["lang"]
        dom = f"encyclopedia_stem_{lang}"
        add_doc(
            f"wiki_{lang}_{idx}", art["text"], dom, lang,
            f"Wikipedia ({lang.upper()})", art["url"], "Wikimedia Foundation",
            "CC BY-SA 4.0", "https://creativecommons.org/licenses/by-sa/4.0/",
            f"Wikipedia contributors, '{art['title']}', CC BY-SA 4.0"
        )
    print(f"Batch B (Wikipedia EN/HI): {len(docs)} total docs, {sum(d['tokens_count'] for d in docs):,} total tokens.")

    # Partition Disjoint Splits (90/5/5)
    random.seed(42)
    random.shuffle(docs)
    n = len(docs)
    n_val, n_test = int(n * 0.05), int(n * 0.05)
    splits = {
        "test": docs[:n_test],
        "val": docs[n_test:n_test + n_val],
        "train": docs[n_test + n_val:],
    }
    split_map = {}
    for sname, sdocs in splits.items():
        sp_path = SPLITS_DIR / f"corpus_v7_expanded_{sname}.jsonl"
        with open(sp_path, "w", encoding="utf-8") as f:
            for d in sdocs:
                split_map[d["id"]] = sname
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    with open(OUT_DIR / "source_manifest.jsonl", "w", encoding="utf-8") as f:
        for pr in provenance_records:
            pr["split"] = split_map.get(pr["document_id"], "unknown")
            f.write(json.dumps(pr, ensure_ascii=False) + "\n")

    with open(OUT_DIR / "quarantine_manifest.jsonl", "w", encoding="utf-8") as f:
        for qr in quarantine_records:
            f.write(json.dumps(qr, ensure_ascii=False) + "\n")

    total_tokens = sum(d["tokens_count"] for d in docs)
    manifest = {
        "mission": "NR-063",
        "dataset_name": "Corpus V7 Expanded",
        "creation_timestamp": ts,
        "total_documents": len(docs),
        "total_usable_tokens": total_tokens,
        "target_tokens": 35000000,
        "deficit_tokens": 35000000 - total_tokens,
        "pct_of_target": round((total_tokens / 35000000) * 100, 2),
        "splits": {k: {"documents": len(v), "tokens": sum(d["tokens_count"] for d in v)} for k, v in splits.items()},
        "domain_distribution": domain_stats,
        "language_distribution": lang_stats,
        "quarantined_count": len(quarantine_records),
        "duration_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "corpus_v7_expanded_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done in {time.time()-t0:.2f}s | Total clean tokens: {total_tokens:,}")


if __name__ == "__main__":
    main()
