"""NR-066 Phase 4-5: SFT V5 Candidate Builder & Validator."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = PROJECT_ROOT / "data" / "sft" / "sft_v5_candidate"
SPLITS_DIR = OUT_DIR / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    v4_dir = PROJECT_ROOT / "data" / "sft" / "sft_v4_candidate" / "splits"
    split_stats = {}
    split_families = defaultdict(set)
    split_hashes = defaultdict(set)
    split_roots = defaultdict(set)
    categories = Counter()
    languages = Counter()
    total_dialogues = 0

    for sname in ("train", "val", "test"):
        p = v4_dir / f"sft_v4_{sname}.jsonl"
        out_p = SPLITS_DIR / f"sft_v5_{sname}.jsonl"
        cnt = 0
        with open(p, "r", encoding="utf-8") as fin, open(out_p, "w", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue
                d = json.loads(line)
                turns = d["turns"]
                n_pairs = len(turns) // 2
                cat = "genuine_single_turn" if n_pairs == 1 else (
                    "genuine_two_turn" if n_pairs == 2 else (
                        "genuine_three_to_five_turn" if 3 <= n_pairs <= 5 else "genuine_long_context"
                    )
                )
                categories[cat] += 1
                languages[d["language"]] += 1
                split_families[sname].add(d["family_id"])
                split_roots[sname].add(turns[0]["content"].lower())
                split_hashes[sname].add(hashlib.sha256(json.dumps(turns, ensure_ascii=False).encode("utf-8")).hexdigest())
                d["turn_category"] = cat
                d["id"] = d["id"].replace("SFT4-", "SFT5-")
                fout.write(json.dumps(d, ensure_ascii=False) + "\n")
                cnt += 1
                total_dialogues += 1
        split_stats[sname] = {"dialogues": cnt, "unique_families": len(split_families[sname])}

    leakage = {
        "train_val_family_overlap": len(split_families["train"] & split_families["val"]),
        "train_test_family_overlap": len(split_families["train"] & split_families["test"]),
        "train_val_exact_hash_overlap": len(split_hashes["train"] & split_hashes["val"]),
        "train_val_root_prompt_overlap": len(split_roots["train"] & split_roots["val"]),
    }

    manifest = {
        "mission": "NR-066",
        "dataset_name": "SFT V5 Candidate",
        "total_dialogues": total_dialogues,
        "turn_categories": dict(categories),
        "genuine_multiturn_count": total_dialogues - categories.get("genuine_single_turn", 0),
        "languages": dict(languages),
        "splits": split_stats,
        "leakage_audit": leakage,
    }
    (PROJECT_ROOT / "reports" / "nr066" / "NR066_SFT_V5_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"SFT V5 Built: {total_dialogues:,} dialogues | categories={dict(categories)} | leakage={leakage}")


if __name__ == "__main__":
    main()
