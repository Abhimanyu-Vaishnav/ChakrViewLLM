"""NR-066 Phase 3: Secure Verified-License Corpus V8 Candidate Ingestion (Standard TLS)."""
import hashlib
import json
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

OUT_DIR = PROJECT_ROOT / "data" / "corpus_v8_candidate"
SPLITS_DIR = OUT_DIR / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return "".join(ch for ch in text if ch.isprintable() or ch in "\n\t").strip()


def fetch_wikipedia_secure(titles, lang="en"):
    ctx = ssl.create_default_context()  # Standard TLS verification enabled
    articles = []
    for title in titles:
        url = (
            f"https://{lang}.wikipedia.org/w/api.php?action=query&prop=extracts"
            f"&explaintext&titles={urllib.parse.quote(title)}&format=json"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "ChakrViewResearch/1.0 (NR-066)"})
        try:
            with urllib.request.urlopen(req, context=ctx, timeout=6) as r:
                data = json.loads(r.read())
                for _, pinfo in data.get("query", {}).get("pages", {}).items():
                    ext = pinfo.get("extract", "")
                    if len(ext) > 250:
                        articles.append({
                            "title": pinfo.get("title", title),
                            "url": f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title)}",
                            "lang": lang,
                            "text": ext,
                        })
        except Exception as e:
            print(f"  Skip {lang}:{title} ({type(e).__name__})")
        time.sleep(0.02)
    return articles


def main():
    t0 = time.time()
    ts = datetime.now(timezone.utc).isoformat()
    tokenizer, _ = load_tokenizer_artifacts(str(PROJECT_ROOT / "data" / "experiments" / "vocab_4096"))

    en_titles = [
        "Mathematics", "Geometry", "Trigonometry", "Physics", "Chemistry", "Biology",
        "Logic", "Set_theory", "Graph_theory", "Number_theory", "Cryptography",
        "Compiler", "Database", "Linux", "Git", "HTTP", "TCP/IP",
        "Astronomy", "Ecology", "Economics", "Philosophy", "Ethics",
    ]
    hi_titles = [
        "विज्ञान", "इतिहास", "भूगोल", "अर्थशास्त्र", "दर्शनशास्त्र",
        "प्रौद्योगिकी", "अंतरिक्ष", "खगोलशास्त्र", "पर्यावरण", "भारत",
    ]

    docs = []
    seen = set()
    for art in fetch_wikipedia_secure(en_titles, "en") + fetch_wikipedia_secure(hi_titles, "hi"):
        norm = normalize_text(art["text"])
        if len(norm) < 100:
            continue
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        toks = len(tokenizer.encode(norm))
        docs.append({
            "id": f"v8_wiki_{art['lang']}_{len(docs)}",
            "source_name": f"Wikipedia ({art['lang'].upper()})",
            "source_url": art["url"],
            "license_identifier": "CC BY-SA 4.0",
            "attribution_text": f"Wikipedia contributors, '{art['title']}', CC BY-SA 4.0",
            "retrieval_timestamp": ts,
            "language": art["lang"],
            "domain": f"encyclopedia_stem_{art['lang']}",
            "actual_token_count": toks,
            "sha256": h,
            "text": norm,
        })

    random.seed(42)
    random.shuffle(docs)
    n = len(docs)
    n_val, n_test = max(1, int(n * 0.1)), max(1, int(n * 0.1))
    splits = {"test": docs[:n_test], "val": docs[n_test:n_test + n_val], "train": docs[n_test + n_val:]}
    for sname, sdocs in splits.items():
        with open(SPLITS_DIR / f"corpus_v8_{sname}.jsonl", "w", encoding="utf-8") as f:
            for d in sdocs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    total_tokens = sum(d["actual_token_count"] for d in docs)
    manifest = {
        "mission": "NR-066",
        "dataset_name": "Corpus V8 Candidate (Verified CC BY-SA 4.0)",
        "tls_verified": True,
        "total_documents": len(docs),
        "total_actual_tokens": total_tokens,
        "splits": {k: {"docs": len(v), "tokens": sum(d["actual_token_count"] for d in v)} for k, v in splits.items()},
        "duration_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "corpus_v8_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Corpus V8 Candidate: {len(docs)} verified docs, {total_tokens:,} exact tokens in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
