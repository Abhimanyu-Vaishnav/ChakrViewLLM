"""NR-107 Dataset Preparation: Balanced Copy, Correction (with Superseded Spans), and Abstention."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "sft" / "nr107"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PREFIXES = ["AX", "BK", "DM", "FN", "GR", "KT", "LP", "MV", "PR", "ST", "TR", "ZN"]
TRAIN_NOUNS = ["token", "locker", "passcode", "credential", "keycard", "serial", "pin", "access"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_correction_or_abstention(idx: int, split: str, cat: str, rng: random.Random) -> dict:
    p1, p2 = rng.choice(TRAIN_PREFIXES), rng.choice(TRAIN_PREFIXES)
    n1 = rng.choice(TRAIN_NOUNS)
    n2 = rng.choice([n for n in TRAIN_NOUNS if n != n1])
    id1 = f"{p1}-{rng.randint(1000, 9999)}"
    id2 = f"{p2}-{rng.randint(1000, 9999)}"
    while id2 == id1:
        id2 = f"{p2}-{rng.randint(1000, 9999)}"

    if cat == "correction":
        prompt = f"User: My {n1} is {id1}.\nAssistant: Okay.\nUser: Actually update it to {id2}.\nUser: What is my current {n1}?\nAssistant:"
        return {
            "id": f"NR107-{split}-{idx:04d}",
            "category": "correction",
            "serialized_prompt": prompt,
            "target_response": id2,
            "gate_mode": "copy",
            "superseded_id": id1,
            "replacement_id": id2,
        }
    else:
        prompt = f"User: My {n1} is {id1}.\nUser: What is my {n2}?\nAssistant:"
        return {
            "id": f"NR107-{split}-{idx:04d}",
            "category": "abstention",
            "serialized_prompt": prompt,
            "target_response": "I don't know; that wasn't provided.",
            "gate_mode": "vocab",
            "superseded_id": None,
            "replacement_id": None,
        }


def main():
    rng = random.Random(10701)
    nr097_train = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr097" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    nr097_val = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr097" / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in nr097_train + nr097_val:
        r.setdefault("gate_mode", "vocab" if r.get("category") == "abstention" else "copy")
        r.setdefault("superseded_id", None)
        r.setdefault("replacement_id", None)

    def build_split(split: str, n_total: int, replay_pool):
        n_replay = int(n_total * 0.40)
        n_corr = int(n_total * 0.25)
        n_abst = n_total - n_replay - n_corr
        recs = rng.sample(replay_pool, n_replay)
        for i in range(n_corr):
            recs.append(make_correction_or_abstention(i, split, "correction", rng))
        for i in range(n_abst):
            recs.append(make_correction_or_abstention(n_corr + i, split, "abstention", rng))
        rng.shuffle(recs)
        return recs

    splits = {
        "train": build_split("train", 2000, nr097_train),
        "validation": build_split("validation", 300, nr097_val),
        "test": build_split("test", 300, nr097_val),
    }

    manifest = {"seed": 10701, "splits": {}}
    for name, recs in splits.items():
        p = OUT_DIR / f"{name}.jsonl"
        p.write_text("\n".join(json.dumps(x) for x in recs) + "\n", encoding="utf-8")
        manifest["splits"][name] = {
            "count": len(recs),
            "sha256": sha256_file(p),
            "categories": dict(Counter(x.get("category", "unknown") for x in recs)),
            "gate_modes": dict(Counter(x.get("gate_mode", "vocab") for x in recs)),
            "superseded_count": sum(1 for x in recs if x.get("superseded_id")),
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
