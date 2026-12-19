"""NR-067 Phase 5: SFT V5 Complete Structural & Pairwise Leakage Audit."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def main():
    v5_dir = PROJECT_ROOT / "data" / "sft" / "sft_v5_candidate" / "splits"
    split_hashes = defaultdict(set)
    split_ids = defaultdict(set)
    split_families = defaultdict(set)
    split_roots = defaultdict(set)
    role_errors = 0
    empty_errors = 0
    total = 0
    langs = Counter()
    cats = Counter()

    for sname in ("train", "val", "test"):
        p = v5_dir / f"sft_v5_{sname}.jsonl"
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                total += 1
                turns = d.get("turns", [])
                if len(turns) < 2 or turns[0].get("role") != "user" or turns[1].get("role") != "assistant":
                    role_errors += 1
                if any(not t.get("content", "").strip() for t in turns):
                    empty_errors += 1
                langs[d.get("language", "unknown")] += 1
                cats[d.get("turn_category", "unknown")] += 1
                split_ids[sname].add(d["id"])
                split_families[sname].add(d["family_id"])
                split_roots[sname].add(turns[0]["content"].strip().lower())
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

    out = {
        "mission": "NR-067",
        "total_records": total,
        "role_errors": role_errors,
        "empty_errors": empty_errors,
        "languages": dict(langs),
        "turn_categories": dict(cats),
        "genuine_multiturn_count": total - cats.get("genuine_single_turn", 0),
        "pairwise_leakage": pairwise,
    }
    (PROJECT_ROOT / "reports" / "nr067" / "NR067_SFT_V5_STRUCTURAL_AUDIT.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"SFT V5 Audit: {total:,} records | role_errors={role_errors} | empty_errors={empty_errors} | pairwise_max={max(pairwise.values())}")


if __name__ == "__main__":
    main()
