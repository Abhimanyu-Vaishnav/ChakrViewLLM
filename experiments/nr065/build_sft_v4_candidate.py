"""NR-065 Phase 4: Build SFT V4 Candidate (Genuine Multi-Turn + Clean Single-Turn)."""
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = PROJECT_ROOT / "data" / "sft" / "sft_v4_candidate"
SPLITS_DIR = OUT_DIR / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    rng = random.Random(42)
    records = []
    seen_hashes = set()

    # 1. Check m3_conversational for genuine multi-turn dialogues
    m3_dir = PROJECT_ROOT / "data" / "sft" / "m3_conversational" / "splits"
    m3_loaded = 0
    if m3_dir.exists():
        for p in m3_dir.glob("*.jsonl"):
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    turns = obj.get("turns") or obj.get("messages") or []
                    if len(turns) >= 2:
                        h = hashlib.sha256(json.dumps(turns, ensure_ascii=False).encode("utf-8")).hexdigest()
                        if h not in seen_hashes:
                            seen_hashes.add(h)
                            records.append({
                                "family_id": f"m3_{h[:12]}",
                                "source": "m3_conversational",
                                "language": obj.get("language", "en"),
                                "turns": turns,
                            })
                            m3_loaded += 1

    # 2. Load clean deduplicated SFT V3.1 records
    v31_dir = PROJECT_ROOT / "data" / "sft" / "sft_v3_1" / "splits"
    v31_loaded = 0
    for sname in ("train", "val", "test"):
        p = v31_dir / f"sft_v3_1_{sname}.jsonl"
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                turns = obj["turns"]
                h = hashlib.sha256(json.dumps(turns, ensure_ascii=False).encode("utf-8")).hexdigest()
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    records.append({
                        "family_id": obj["family_id"],
                        "source": obj["source"],
                        "language": obj["language"],
                        "turns": turns,
                    })
                    v31_loaded += 1

    rng.shuffle(records)
    n = len(records)
    n_val, n_test = int(n * 0.05), int(n * 0.05)
    splits = {"test": records[:n_test], "val": records[n_test:n_test + n_val], "train": records[n_test + n_val:]}

    split_stats = {}
    split_families = defaultdict(set)
    turn_dist = Counter()
    lang_dist = Counter()

    for sname, s_list in splits.items():
        with open(SPLITS_DIR / f"sft_v4_{sname}.jsonl", "w", encoding="utf-8") as f:
            for idx, r in enumerate(s_list):
                n_pairs = len(r["turns"]) // 2
                turn_dist[f"{n_pairs}_turn"] += 1
                lang_dist[r["language"]] += 1
                split_families[sname].add(r["family_id"])
                out = {
                    "id": f"SFT4-{sname.upper()}-{idx:05d}",
                    "family_id": r["family_id"],
                    "source": r["source"],
                    "language": r["language"],
                    "turns_count": len(r["turns"]),
                    "turns": r["turns"],
                }
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
        split_stats[sname] = {"dialogues": len(s_list), "unique_families": len(split_families[sname])}

    leakage = {
        "train_val_family_overlap": len(split_families["train"] & split_families["val"]),
        "train_test_family_overlap": len(split_families["train"] & split_families["test"]),
    }
    manifest = {
        "mission": "NR-065",
        "dataset_name": "SFT V4 Candidate",
        "total_dialogues": n,
        "m3_conversational_loaded": m3_loaded,
        "sft_v3_1_loaded": v31_loaded,
        "turn_pair_distribution": dict(turn_dist),
        "language_distribution": dict(lang_dist),
        "splits": split_stats,
        "leakage_audit": leakage,
    }
    (PROJECT_ROOT / "reports" / "nr065" / "NR065_SFT_V4_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"SFT V4 Built: {n:,} dialogues | turn_dist={dict(turn_dist)} | leakage={leakage}")


if __name__ == "__main__":
    main()
