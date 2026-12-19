"""NR-110 Dataset Preparation: Relevance-Aware Copy, Correction, and Abstention."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "sft" / "nr110"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    rng = random.Random(11001)
    nr107_train = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr107" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    nr107_val = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr107" / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    nr107_test = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr107" / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    for r in nr107_train + nr107_val + nr107_test:
        if r.get("category") == "abstention":
            r["rel_mode"] = "irrelevant_hard_neg"
        elif r.get("superseded_id"):
            r["rel_mode"] = "correction_with_superseded"
        else:
            r["rel_mode"] = "relevant_copy_or_vocab"

    manifest = {"seed": 11001, "splits": {}}
    for name, recs in [("train", nr107_train), ("validation", nr107_val), ("test", nr107_test)]:
        p = OUT_DIR / f"{name}.jsonl"
        p.write_text("\n".join(json.dumps(x) for x in recs) + "\n", encoding="utf-8")
        manifest["splits"][name] = {
            "count": len(recs),
            "sha256": sha256_file(p),
            "rel_modes": dict(Counter(x["rel_mode"] for x in recs)),
        }

    nr093_set = set((ROOT / "data" / "sft" / "nr093" / "challenge_200.jsonl").read_text(encoding="utf-8").splitlines())
    nr097_test_set = set((ROOT / "data" / "sft" / "nr097" / "test.jsonl").read_text(encoding="utf-8").splitlines())
    train_set = set((OUT_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines())
    manifest["leakage_check"] = {
        "nr093_exact_overlap": len(train_set & nr093_set),
        "nr097_test_exact_overlap": len(train_set & nr097_test_set),
    }
    (OUT_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
