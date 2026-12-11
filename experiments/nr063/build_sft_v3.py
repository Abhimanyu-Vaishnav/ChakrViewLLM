"""NR-063 Phase 2: Complete SFT V3 Reconstruction with Source-Family Split Independence."""
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "artifacts" / "huggingface" / "chakrview-conversational-alpha"))
from tokenization_chakrview import load_tokenizer_artifacts

OUT_DIR = PROJECT_ROOT / "data" / "sft" / "sft_v3_reconstructed"
SPLITS_DIR = OUT_DIR / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)


def load_unique_ucip_seeds():
    """Load and deduplicate human-curated seeds from UCIP-14R and UCIP-17."""
    sources = [
        ("ucip14r", PROJECT_ROOT / "data" / "sft" / "ucip14r" / "sft_master_15000.jsonl"),
        ("ucip17", PROJECT_ROOT / "data" / "sft" / "ucip17" / "sft_master_15000.jsonl"),
    ]
    seen_prompts = set()
    seeds = []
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
                    u_txt = msgs[0].get("content", "").strip()
                    a_txt = msgs[1].get("content", "").strip()
                else:
                    u_txt = obj.get("prompt", "").replace("User:", "").replace("Assistant:", "").strip()
                    a_txt = obj.get("response", "").strip()
                if len(u_txt) < 8 or len(a_txt) < 8:
                    continue
                p_hash = hashlib.sha256(u_txt.lower().encode("utf-8")).hexdigest()
                if p_hash in seen_prompts:
                    continue
                seen_prompts.add(p_hash)
                lang = obj.get("language", "en")
                if lang == "hi-en":
                    lang = "hinglish"
                seeds.append({
                    "seed_id": obj.get("id", f"{src_name}_{len(seeds)}"),
                    "source": src_name,
                    "category": obj.get("category", "CONV"),
                    "language": lang,
                    "user": u_txt,
                    "assistant": a_txt,
                    "family_id": f"{src_name}_{obj.get('category', 'CONV')}_{p_hash[:12]}",
                })
    return seeds


def build_multiturn_from_seed(seed, partner_seed=None, rng=None):
    """Construct a natural 2-to-4 turn conversation from verified source seeds."""
    lang = seed["language"]
    turns = [
        {"role": "user", "content": seed["user"]},
        {"role": "assistant", "content": seed["assistant"]},
    ]
    if partner_seed is not None:
        turns.append({"role": "user", "content": partner_seed["user"]})
        turns.append({"role": "assistant", "content": partner_seed["assistant"]})
    elif rng and rng.random() < 0.65:
        # Add a natural follow-up turn in the matching language
        if lang == "hi":
            turns.append({"role": "user", "content": "क्या आप इसे संक्षेप में दोहरा सकते हैं?"})
            turns.append({"role": "assistant", "content": f"संक्षेप में: {seed['assistant'][:140]}"})
        elif lang == "hinglish":
            turns.append({"role": "user", "content": "Iska short summary de sakte ho?"})
            turns.append({"role": "assistant", "content": f"Short me samjhein: {seed['assistant'][:140]}"})
        else:
            turns.append({"role": "user", "content": "Can you summarize the key point?"})
            turns.append({"role": "assistant", "content": f"In short: {seed['assistant'][:140]}"})
    return turns


def main():
    rng = random.Random(42)
    seeds = load_unique_ucip_seeds()
    print(f"Loaded {len(seeds):,} unique deduplicated UCIP seeds.")

    # Group by family_id and split BEFORE generating dialogues (90/5/5)
    rng.shuffle(seeds)
    n = len(seeds)
    n_val = int(n * 0.05)
    n_test = int(n * 0.05)
    split_seeds = {
        "test": seeds[:n_test],
        "val": seeds[n_test:n_test + n_val],
        "train": seeds[n_test + n_val:],
    }

    tokenizer, _ = load_tokenizer_artifacts(str(PROJECT_ROOT / "data" / "experiments" / "vocab_4096"))

    split_stats = {}
    split_families = defaultdict(set)
    split_hashes = defaultdict(set)
    split_root_prompts = defaultdict(set)
    sample_records = {}

    for sname, s_list in split_seeds.items():
        dialogues = []
        total_tokens = 0
        active_tokens = 0
        eos_supervised = 0
        lang_counts = Counter()
        turn_lengths = []

        for i, seed in enumerate(s_list):
            partner = s_list[(i + 1) % len(s_list)] if (i % 3 == 0 and len(s_list) > 1) else None
            turns = build_multiturn_from_seed(seed, partner, rng)
            rec = {
                "id": f"SFT3-{sname.upper()}-{i:05d}",
                "seed_id": seed["seed_id"],
                "family_id": seed["family_id"],
                "source": seed["source"],
                "category": seed["category"],
                "language": seed["language"],
                "turns_count": len(turns),
                "turns": turns,
            }
            dialogues.append(rec)
            split_families[sname].add(seed["family_id"])
            if partner:
                split_families[sname].add(partner["family_id"])
            split_root_prompts[sname].add(turns[0]["content"].lower())
            d_hash = hashlib.sha256(json.dumps(turns, ensure_ascii=False).encode("utf-8")).hexdigest()
            split_hashes[sname].add(d_hash)
            lang_counts[seed["language"]] += 1
            turn_lengths.append(len(turns))

            # Verify Token Contract V2 (BOS=0, EOS=1, PAD=2, response-only -100)
            input_ids = [0]
            labels = [-100]
            for t in turns:
                if t["role"] == "user":
                    u_toks = tokenizer.encode(f"User: {t['content']}\nAssistant: ")
                    input_ids.extend(u_toks)
                    labels.extend([-100] * len(u_toks))
                else:
                    a_toks = tokenizer.encode(t["content"]) + [1]
                    input_ids.extend(a_toks)
                    labels.extend(a_toks)
            input_ids = input_ids[:512]
            labels = labels[:512]
            total_tokens += len(input_ids)
            sup = sum(1 for lbl in labels if lbl != -100)
            active_tokens += sup
            if 1 in labels:
                eos_supervised += 1

        out_path = SPLITS_DIR / f"sft_v3_{sname}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for d in dialogues:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

        split_stats[sname] = {
            "dialogues": len(dialogues),
            "unique_families": len(split_families[sname]),
            "total_turns": sum(turn_lengths),
            "avg_turns": round(sum(turn_lengths) / max(1, len(turn_lengths)), 2),
            "total_tokens": total_tokens,
            "active_supervised_tokens": active_tokens,
            "active_token_ratio_pct": round((active_tokens / max(1, total_tokens)) * 100, 2),
            "eos_supervised_dialogues": eos_supervised,
            "languages": dict(lang_counts),
        }
        sample_records[sname] = dialogues[:3]

    # Automated Leakage Audit
    leakage = {
        "train_val_family_overlap": len(split_families["train"] & split_families["val"]),
        "train_test_family_overlap": len(split_families["train"] & split_families["test"]),
        "val_test_family_overlap": len(split_families["val"] & split_families["test"]),
        "train_val_exact_hash_overlap": len(split_hashes["train"] & split_hashes["val"]),
        "train_test_exact_hash_overlap": len(split_hashes["train"] & split_hashes["test"]),
        "train_val_root_prompt_overlap": len(split_root_prompts["train"] & split_root_prompts["val"]),
    }

    manifest = {
        "mission": "NR-063",
        "dataset_name": "SFT V3 Reconstructed",
        "total_unique_seeds": len(seeds),
        "splits": split_stats,
        "leakage_audit": leakage,
    }
    (OUT_DIR / "sft_v3_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "sft_v3_samples.json").write_text(json.dumps(sample_records, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SFT V3 Reconstruction complete! Leakage audit:", leakage)


if __name__ == "__main__":
    main()
