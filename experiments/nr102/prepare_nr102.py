"""NR-102 Dataset Preparation & Leakage Audit (No Training)."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "sft" / "nr102"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Strictly disjoint from NR-097 held-out (HZ, CR, PL, WD; vault, badge, safe, permit)
# and NR-093 (NX, VLT, MTR, QNT)
TRAIN_PREFIXES = ["AX", "BK", "DM", "FN", "GR", "KT", "LP", "MV", "PR", "ST", "TR", "ZN"]
TRAIN_NOUNS = ["token", "locker", "passcode", "credential", "keycard", "serial", "pin", "access"]

DISTRACTORS = [
    ("What is caching?", "Fast memory storage."),
    ("Explain DNS briefly.", "DNS maps domain names to IP addresses."),
    ("What is HTTP 200?", "It means OK."),
    ("What is a hash?", "A fixed-size digest of data."),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_record(idx: int, split: str, cat: str, rng: random.Random) -> dict:
    p1 = rng.choice(TRAIN_PREFIXES)
    p2 = rng.choice(TRAIN_PREFIXES)
    n1 = rng.choice(TRAIN_NOUNS)
    n2 = rng.choice([n for n in TRAIN_NOUNS if n != n1])
    id1 = f"{p1}-{rng.randint(1000, 9999)}"
    id2 = f"{p2}-{rng.randint(1000, 9999)}"

    if cat == "delayed_recall":
        n_dist = rng.choice([1, 2, 3, 4])
        turns = [("user", f"My {n1} is {id1}."), ("assistant", "Noted.")]
        for u, a in rng.sample(DISTRACTORS, k=n_dist):
            turns.extend([("user", u), ("assistant", a)])
        turns.append(("user", f"What is my {n1}?"))
        target, gate_mode = id1, "copy"
    elif cat == "immediate_copy":
        turns = [("user", f"My {n1} is {id1}."), ("user", f"What is my {n1}?")]
        target, gate_mode = id1, "copy"
    elif cat == "correction":
        turns = [("user", f"My {n1} is {id1}."), ("assistant", "Okay."), ("user", f"Actually update it to {id2}."), ("user", f"What is my current {n1}?")]
        target, gate_mode = id2, "copy"
    elif cat == "multi_entity":
        turns = [("user", f"My {n1} is {id1} and my {n2} is {id2}."), ("user", f"What is my {n2}?")]
        target, gate_mode = id2, "copy"
    elif cat == "abstention":
        turns = [("user", f"My {n1} is {id1}."), ("user", f"What is my {n2}?")]
        target, gate_mode = "I don't know; that wasn't provided.", "vocab"
    else:  # replay_natural_conv
        q, a = rng.choice(DISTRACTORS)
        turns = [("user", q)]
        target, gate_mode = a, "vocab"

    prompt = "\n".join(f"{'User' if r == 'user' else 'Assistant'}: {t}" for r, t in turns) + "\nAssistant:"
    return {
        "id": f"NR102-{split}-{idx:04d}",
        "category": cat,
        "serialized_prompt": prompt,
        "target_response": target,
        "gate_mode": gate_mode,
        "provenance": "synthetic_nr102_disjoint_v1",
    }


def main():
    rng = random.Random(10201)
    # 70% targeted (delayed_recall heavy), 30% replay
    cats = (
        ["delayed_recall"] * 30
        + ["immediate_copy"] * 10
        + ["correction"] * 10
        + ["multi_entity"] * 10
        + ["abstention"] * 10
        + ["replay_natural_conv"] * 30
    )

    splits = {"train": 2000, "validation": 300, "test": 300}
    manifest = {"seed": 10201, "splits": {}, "leakage_check": {}}

    seen_prompts = set()
    for split, count in splits.items():
        recs = []
        for i in range(count):
            cat = cats[i % len(cats)]
            r = make_record(i, split, cat, rng)
            attempts = 0
            while cat != "replay_natural_conv" and r["serialized_prompt"] in seen_prompts and attempts < 20:
                r = make_record(i, split, cat, rng)
                attempts += 1
            seen_prompts.add(r["serialized_prompt"])
            recs.append(r)

        p = OUT_DIR / f"{split}.jsonl"
        p.write_text("\n".join(json.dumps(x) for x in recs) + "\n", encoding="utf-8")
        manifest["splits"][split] = {
            "count": len(recs),
            "sha256": sha256_file(p),
            "categories": dict(Counter(x["category"] for x in recs)),
            "gate_modes": dict(Counter(x["gate_mode"] for x in recs)),
        }

    # Leakage check against NR-093 and NR-097 test
    nr093_prompts = set((ROOT / "data" / "sft" / "nr093" / "challenge_200.jsonl").read_text(encoding="utf-8").splitlines())
    nr097_prompts = set((ROOT / "data" / "sft" / "nr097" / "test.jsonl").read_text(encoding="utf-8").splitlines())
    manifest["leakage_check"] = {
        "nr093_exact_overlap": len(seen_prompts & nr093_prompts),
        "nr097_test_exact_overlap": len(seen_prompts & nr097_prompts),
    }

    (OUT_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
