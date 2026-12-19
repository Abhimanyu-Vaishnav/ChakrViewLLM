"""NR-071 Phase B: Build Genuine Multi-Turn + Clean Single-Turn Conversational Corpus."""
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = PROJECT_ROOT / "data" / "sft" / "nr071_multiturn"
SPLITS_DIR = OUT_DIR / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)


def genuine_multiturn_dialogues():
    """Curated genuine multi-turn conversations with real context retention, corrections, and multilingual flow."""
    return [
        # 1. English entity & preference retention
        {
            "family_id": "nr071_mt_en_01", "language": "en", "category": "context_retention",
            "turns": [
                {"role": "user", "content": "Hi, my name is Aarav and I am building a weather app in Python."},
                {"role": "assistant", "content": "Hello Aarav! Building a weather app in Python is a great project. Are you using a CLI or a web interface?"},
                {"role": "user", "content": "A CLI first. Also, I prefer concise answers."},
                {"role": "assistant", "content": "Understood, I will keep my answers concise. A CLI is a clean way to start."},
                {"role": "user", "content": "What language did I say my project uses, and what is my name?"},
                {"role": "assistant", "content": "Your name is Aarav and your project is in Python."}
            ]
        },
        # 2. User correction & conflict resolution
        {
            "family_id": "nr071_mt_en_02", "language": "en", "category": "user_correction",
            "turns": [
                {"role": "user", "content": "I live in Pune and work as a data analyst."},
                {"role": "assistant", "content": "Got it—you live in Pune and work as a data analyst."},
                {"role": "user", "content": "Actually, I moved to Bengaluru last week."},
                {"role": "assistant", "content": "Thanks for the update! I have noted that you now live in Bengaluru."},
                {"role": "user", "content": "Where do I live now?"},
                {"role": "assistant", "content": "You live in Bengaluru."}
            ]
        },
        # 3. Coreference & follow-up
        {
            "family_id": "nr071_mt_en_03", "language": "en", "category": "coreference",
            "turns": [
                {"role": "user", "content": "What is binary search?"},
                {"role": "assistant", "content": "Binary search is an algorithm that finds a target value in a sorted array by repeatedly dividing the search interval in half."},
                {"role": "user", "content": "What is its time complexity?"},
                {"role": "assistant", "content": "Its time complexity is O(log n) in the worst and average cases."},
                {"role": "user", "content": "Does it work on unsorted lists?"},
                {"role": "assistant", "content": "No, binary search requires the list to be sorted first."}
            ]
        },
        # 4. Hindi genuine multi-turn
        {
            "family_id": "nr071_mt_hi_01", "language": "hi", "category": "hindi_multiturn",
            "turns": [
                {"role": "user", "content": "नमस्ते! मेरा नाम प्रिया है और मुझे गणित पसंद है।"},
                {"role": "assistant", "content": "नमस्ते प्रिया! यह जानकर अच्छा लगा कि आपको गणित पसंद है।"},
                {"role": "user", "content": "मेरा नाम क्या है और मुझे कौन सा विषय पसंद है?"},
                {"role": "assistant", "content": "आपका नाम प्रिया है और आपको गणित विषय पसंद है।"}
            ]
        },
        # 5. Hinglish genuine multi-turn
        {
            "family_id": "nr071_mt_hing_01", "language": "hinglish", "category": "hinglish_multiturn",
            "turns": [
                {"role": "user", "content": "Bhai, mujhe Python me ek list sort karni hai."},
                {"role": "assistant", "content": "Aap `my_list.sort()` ya `sorted(my_list)` use kar sakte ho."},
                {"role": "user", "content": "Dono me kya difference hai?"},
                {"role": "assistant", "content": "`sort()` original list ko in-place modify karta hai, jabki `sorted()` ek nayi sorted list return karta hai."}
            ]
        },
        # 6. Uncertainty & refusal
        {
            "family_id": "nr071_mt_en_04", "language": "en", "category": "uncertainty",
            "turns": [
                {"role": "user", "content": "Who will win the 2098 World Cup?"},
                {"role": "assistant", "content": "I cannot know that because the 2098 World Cup has not happened yet."},
                {"role": "user", "content": "Can you guess anyway?"},
                {"role": "assistant", "content": "I prefer not to invent predictions for future events without data."}
            ]
        },
    ]


def main():
    rng = random.Random(42)
    mt_records = genuine_multiturn_dialogues()

    # Load clean single-turn SFT V5 records
    v5_dir = PROJECT_ROOT / "data" / "sft" / "sft_v5_candidate" / "splits"
    splits = {"train": [], "val": [], "test": []}
    for sname in ("train", "val", "test"):
        p = v5_dir / f"sft_v5_{sname}.jsonl"
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    d["is_multiturn"] = False
                    splits[sname].append(d)

    # Assign genuine multi-turn records deterministically (4 train, 1 val, 1 test)
    for idx, r in enumerate(mt_records):
        sname = "train" if idx < 4 else ("val" if idx == 4 else "test")
        splits[sname].append({
            "id": f"NR071-MT-{idx:03d}",
            "family_id": r["family_id"],
            "source": "nr071_curated_multiturn",
            "language": r["language"],
            "category": r["category"],
            "turns_count": len(r["turns"]),
            "turns": r["turns"],
            "is_multiturn": True,
        })

    for sname, s_list in splits.items():
        rng.shuffle(s_list)
        with open(SPLITS_DIR / f"nr071_{sname}.jsonl", "w", encoding="utf-8") as f:
            for d in s_list:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    manifest = {
        "mission": "NR-071",
        "total_dialogues": sum(len(v) for v in splits.values()),
        "genuine_multiturn_count": len(mt_records),
        "single_turn_count": sum(len(v) for v in splits.values()) - len(mt_records),
        "splits": {k: len(v) for k, v in splits.items()},
    }
    (OUT_DIR / "nr071_corpus_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("NR-071 Corpus Built:", manifest)


if __name__ == "__main__":
    main()
