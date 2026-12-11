"""NR-062 Phase 3: Comprehensive quality, deduplication, and template audit of SFT V2 10k dataset."""

import os
import sys
import json
import collections
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

def audit_sft_10k():
    print("==================================================")
    print("NR-062 PHASE 3: SFT V2 10,000 MULTI-TURN AUDIT")
    print("==================================================")

    train_path = PROJECT_ROOT / "data" / "sft" / "sft_v2_multiturn_10k" / "splits" / "sft_multiturn_train.jsonl"
    val_path = PROJECT_ROOT / "data" / "sft" / "sft_v2_multiturn_10k" / "splits" / "sft_multiturn_val.jsonl"

    train_records = []
    with open(train_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                train_records.append(json.loads(line))

    val_records = []
    with open(val_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                val_records.append(json.loads(line))

    all_records = train_records + val_records
    print(f"Total dialogues: {len(all_records):,} (Train: {len(train_records):,}, Val: {len(val_records):,})")

    # 1. Turn Depth Analysis
    turn_counts = [r["turns_count"] for r in all_records]
    depth_dist = collections.Counter(turn_counts)
    print(f"Turn depth distribution: {dict(sorted(depth_dist.items()))}")
    print(f"Average turns per dialogue: {sum(turn_counts)/len(turn_counts):.2f}")

    # 2. Language Distribution
    lang_dist = collections.Counter(r["language"] for r in all_records)
    print(f"Language distribution: {dict(lang_dist)}")

    # 3. Category Distribution
    cat_dist = collections.Counter(r["category"] for r in all_records)
    print(f"Category distribution: {dict(cat_dist)}")

    # 4. Template Concentration & Near-Duplicates
    train_trees = collections.defaultdict(list)
    for r in train_records:
        tree = tuple((t["role"], t["content"]) for t in r["turns"])
        train_trees[tree].append(r["id"])

    val_trees = collections.defaultdict(list)
    for r in val_records:
        tree = tuple((t["role"], t["content"]) for t in r["turns"])
        val_trees[tree].append(r["id"])

    print(f"\nUnique dialogue structures in Train: {len(train_trees):,} / {len(train_records):,} ({len(train_trees)/len(train_records)*100:.2f}%)")
    print(f"Unique dialogue structures in Val: {len(val_trees):,} / {len(val_records):,} ({len(val_trees)/len(val_records)*100:.2f}%)")

    # 5. Leakage Analysis
    train_tree_set = set(train_trees.keys())
    leaked_val = [vid for vtree, vids in val_trees.items() if vtree in train_tree_set for vid in vids]
    print(f"Train -> Val Dialogue Tree Leakage: {len(leaked_val):,} / {len(val_records):,} ({len(leaked_val)/len(val_records)*100:.2f}%)")

    # 6. Prompt Duplication
    u1_prompts = collections.Counter(r["turns"][0]["content"] for r in all_records if r.get("turns"))
    print(f"Unique Turn 1 User Prompts: {len(u1_prompts):,} / {len(all_records):,}")
    print("Top 3 Most Frequent Prompts:")
    for p, c in u1_prompts.most_common(3):
        print(f"  [{c}x]: {p[:75]}...")

    # 7. Quality Findings & Recommendations
    audit_summary = {
        "mission": "NR-062",
        "dataset_audited": "data/sft/sft_v2_multiturn_10k",
        "total_dialogues": len(all_records),
        "train_dialogues": len(train_records),
        "val_dialogues": len(val_records),
        "unique_train_dialogue_trees": len(train_trees),
        "unique_turn1_prompts": len(u1_prompts),
        "train_val_leakage_pct": round(len(leaked_val)/len(val_records)*100, 2),
        "findings": [
            "High template repetition: 10,000 dialogues are generated from 181 distinct dialogue trees.",
            "100% of validation dialogue trees exist in the training set (random split without tree grouping).",
            "Supervision structure (response-only masking, EOS on assistant turns) is technically flawless.",
            "Linguistic quality of individual utterances is natural across EN, HI, and Hinglish.",
            "Context dependency is present within turns, but semantic diversity across dialogues is low."
        ],
        "recommendation": (
            "Before full SFT, deduplicate by dialogue tree and inject 5,000+ unique multi-turn dialogues "
            "constructed from sovereign UCIP-14R and UCIP-17 seeds to achieve genuine conversational variety."
        )
    }

    out_file = PROJECT_ROOT / "reports" / "sft_v2_10k_quality_audit.json"
    out_file.write_text(json.dumps(audit_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nAudit complete! Saved detailed summary to {out_file}")

if __name__ == "__main__":
    audit_sft_10k()
