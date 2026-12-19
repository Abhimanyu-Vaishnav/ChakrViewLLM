"""NR-064 Phase 4: SFT V3.1 Quality-First Dataset Reconstruction (No Fake Multi-Turn)."""
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "artifacts" / "huggingface" / "chakrview-conversational-alpha"))
from tokenization_chakrview import load_tokenizer_artifacts

OUT_DIR = PROJECT_ROOT / "data" / "sft" / "sft_v3_1"
SPLITS_DIR = OUT_DIR / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)


def load_curated_ucip_records():
    sources = [
        ("ucip14r", PROJECT_ROOT / "data" / "sft" / "ucip14r" / "sft_master_15000.jsonl"),
        ("ucip17", PROJECT_ROOT / "data" / "sft" / "ucip17" / "sft_master_15000.jsonl"),
    ]
    seen_prompts = set()
    records = []
    quarantined = 0
    for src_name, path in sources:
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                msgs = obj.get("messages", [])
                if len(msgs) >= 2:
                    turns = [{"role": m["role"], "content": m["content"].strip()} for m in msgs if m.get("content", "").strip()]
                else:
                    u = obj.get("prompt", "").replace("User:", "").replace("Assistant:", "").strip()
                    a = obj.get("response", "").strip()
                    turns = [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
                if len(turns) < 2 or len(turns[0]["content"]) < 8 or len(turns[1]["content"]) < 8:
                    quarantined += 1
                    continue
                p_hash = hashlib.sha256(turns[0]["content"].lower().encode("utf-8")).hexdigest()
                if p_hash in seen_prompts:
                    quarantined += 1
                    continue
                seen_prompts.add(p_hash)
                lang = obj.get("language", "en")
                if lang == "hi-en":
                    lang = "hinglish"
                records.append({
                    "seed_id": obj.get("id", f"{src_name}_{len(records)}"),
                    "family_id": f"{src_name}_{obj.get('category', 'CONV')}_{p_hash[:12]}",
                    "source": src_name,
                    "category": obj.get("category", "CONV"),
                    "language": lang,
                    "turns": turns,
                })
    return records, quarantined


def main():
    rng = random.Random(42)
    records, quarantined = load_curated_ucip_records()
    rng.shuffle(records)

    n = len(records)
    n_val, n_test = int(n * 0.05), int(n * 0.05)
    splits = {
        "test": records[:n_test],
        "val": records[n_test:n_test + n_val],
        "train": records[n_test + n_val:],
    }

    tokenizer, _ = load_tokenizer_artifacts(str(PROJECT_ROOT / "data" / "experiments" / "vocab_4096"))
    split_stats = {}
    split_families = defaultdict(set)
    split_hashes = defaultdict(set)
    split_roots = defaultdict(set)

    for sname, s_list in splits.items():
        total_toks = 0
        active_toks = 0
        eos_sup = 0
        lang_counts = Counter()
        multi_turn_cnt = 0
        single_turn_cnt = 0

        out_path = SPLITS_DIR / f"sft_v3_1_{sname}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for idx, rec in enumerate(s_list):
                rec_out = {
                    "id": f"SFT31-{sname.upper()}-{idx:05d}",
                    "seed_id": rec["seed_id"],
                    "family_id": rec["family_id"],
                    "source": rec["source"],
                    "category": rec["category"],
                    "language": rec["language"],
                    "turns_count": len(rec["turns"]),
                    "turns": rec["turns"],
                }
                f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")

                if len(rec["turns"]) > 2:
                    multi_turn_cnt += 1
                else:
                    single_turn_cnt += 1

                split_families[sname].add(rec["family_id"])
                split_roots[sname].add(rec["turns"][0]["content"].lower())
                split_hashes[sname].add(hashlib.sha256(json.dumps(rec["turns"], ensure_ascii=False).encode("utf-8")).hexdigest())
                lang_counts[rec["language"]] += 1

                ids, lbls = [0], [-100]
                for t in rec["turns"]:
                    if t["role"] == "user":
                        ut = tokenizer.encode(f"User: {t['content']}\nAssistant: ")
                        ids.extend(ut)
                        lbls.extend([-100] * len(ut))
                    else:
                        at = tokenizer.encode(t["content"]) + [1]
                        ids.extend(at)
                        lbls.extend(at)
                ids = ids[:512]
                lbls = lbls[:512]
                total_toks += len(ids)
                active_toks += sum(1 for l in lbls if l != -100)
                if 1 in lbls:
                    eos_sup += 1

        split_stats[sname] = {
            "dialogues": len(s_list),
            "single_turn_dialogues": single_turn_cnt,
            "multi_turn_dialogues": multi_turn_cnt,
            "unique_families": len(split_families[sname]),
            "total_tokens": total_toks,
            "active_supervised_tokens": active_toks,
            "active_token_ratio_pct": round(active_toks / max(1, total_toks) * 100, 2),
            "eos_supervision_rate_pct": round(eos_sup / max(1, len(s_list)) * 100, 2),
            "languages": dict(lang_counts),
        }

    leakage = {
        "train_val_family_overlap": len(split_families["train"] & split_families["val"]),
        "train_test_family_overlap": len(split_families["train"] & split_families["test"]),
        "train_val_exact_hash_overlap": len(split_hashes["train"] & split_hashes["val"]),
        "train_val_root_prompt_overlap": len(split_roots["train"] & split_roots["val"]),
    }

    manifest = {
        "mission": "NR-064",
        "dataset_name": "SFT V3.1 Quality-First",
        "total_accepted_dialogues": n,
        "quarantined_duplicates_or_invalid": quarantined,
        "splits": split_stats,
        "leakage_audit": leakage,
    }
    (OUT_DIR / "sft_v3_1_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SFT V3.1 Built: {n:,} accepted, {quarantined:,} quarantined | Leakage: {leakage}")


if __name__ == "__main__":
    main()
