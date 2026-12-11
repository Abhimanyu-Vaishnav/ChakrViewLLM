"""NR-105 Dataset Preparation: 50% NR-097 Replay + 50% NR-102 Disjoint Recovery."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "sft" / "nr105"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    rng = random.Random(10501)
    nr097_train = load_jsonl(ROOT / "data" / "sft" / "nr097" / "train.jsonl")
    nr097_val = load_jsonl(ROOT / "data" / "sft" / "nr097" / "validation.jsonl")
    nr102_train = load_jsonl(ROOT / "data" / "sft" / "nr102" / "train.jsonl")
    nr102_val = load_jsonl(ROOT / "data" / "sft" / "nr102" / "validation.jsonl")
    nr102_test = load_jsonl(ROOT / "data" / "sft" / "nr102" / "test.jsonl")

    for r in nr097_train + nr097_val:
        if "gate_mode" not in r:
            r["gate_mode"] = "vocab" if r.get("category") == "abstention" else "copy"

    train_recs = rng.sample(nr097_train, 1000) + rng.sample(nr102_train, 1000)
    val_recs = rng.sample(nr097_val, 150) + rng.sample(nr102_val, 150)
    test_recs = nr102_test[:300]
    rng.shuffle(train_recs)
    rng.shuffle(val_recs)

    manifest = {"seed": 10501, "splits": {}}
    for name, recs in [("train", train_recs), ("validation", val_recs), ("test", test_recs)]:
        p = OUT_DIR / f"{name}.jsonl"
        p.write_text("\n".join(json.dumps(x) for x in recs) + "\n", encoding="utf-8")
        manifest["splits"][name] = {
            "count": len(recs),
            "sha256": sha256_file(p),
            "categories": dict(Counter(x.get("category", "unknown") for x in recs)),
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
