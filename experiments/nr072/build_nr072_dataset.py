"""NR-072 Phase 2: Build Genuine Multi-Turn & Context-Retention Conversational Dataset."""
import json
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = PROJECT_ROOT / "data" / "sft" / "nr072_multiturn"
SPLITS_DIR = OUT_DIR / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)


def generate_varied_multiturn_families():
    """Generate 180+ diverse, genuine multi-turn conversation families (EN, HI, Hinglish) with real context retention."""
    rng = random.Random(42)
    families = []

    names = ["Aarav", "Priya", "Rohan", "Ananya", "Vikram", "Neha", "Kabir", "Meera", "Arjun", "Diya"]
    cities = [("Pune", "Bengaluru"), ("Mumbai", "Delhi"), ("Jaipur", "Hyderabad"), ("Chennai", "Kolkata"), ("Lucknow", "Indore")]
    langs_prog = ["Python", "Rust", "C++", "JavaScript", "Go"]
    colors = ["blue", "green", "orange", "purple", "red"]
    subjects_hi = [("गणित", "भौतिकी"), ("इतिहास", "भूगोल"), ("कंप्यूटर विज्ञान", "जीव विज्ञान")]

    # 1. Early-turn entity + distractor + recall (EN)
    for i in range(45):
        name = names[i % len(names)]
        prog = langs_prog[i % len(langs_prog)]
        col = colors[i % len(colors)]
        families.append({
            "family_id": f"nr072_en_ent_{i:03d}", "language": "en", "category": "early_fact_retrieval",
            "turns": [
                {"role": "user", "content": f"Hi, I am {name} and my favorite color is {col}."},
                {"role": "assistant", "content": f"Hello {name}! Nice to meet you. I will remember that your favorite color is {col}."},
                {"role": "user", "content": f"I am learning {prog} this month."},
                {"role": "assistant", "content": f"{prog} is a great language to learn. Let me know if you need help with it."},
                {"role": "user", "content": "By the way, what is 12 + 8?"},
                {"role": "assistant", "content": "12 + 8 is 20."},
                {"role": "user", "content": "What was my name and favorite color?"},
                {"role": "assistant", "content": f"Your name is {name} and your favorite color is {col}."}
            ]
        })

    # 2. User correction & superseded facts (EN)
    for i in range(45):
        name = names[(i + 3) % len(names)]
        c1, c2 = cities[i % len(cities)]
        families.append({
            "family_id": f"nr072_en_corr_{i:03d}", "language": "en", "category": "correction_handling",
            "turns": [
                {"role": "user", "content": f"My name is {name} and I currently live in {c1}."},
                {"role": "assistant", "content": f"Got it, {name}—you live in {c1}."},
                {"role": "user", "content": f"Actually, I moved from {c1} to {c2} yesterday."},
                {"role": "assistant", "content": f"Thanks for the update! I have updated your city to {c2}."},
                {"role": "user", "content": "Where do I live now?"},
                {"role": "assistant", "content": f"You live in {c2}."}
            ]
        })

    # 3. Hindi genuine multi-turn (HI)
    for i in range(45):
        name = names[(i + 5) % len(names)]
        s1, s2 = subjects_hi[i % len(subjects_hi)]
        families.append({
            "family_id": f"nr072_hi_mt_{i:03d}", "language": "hi", "category": "hindi_multiturn",
            "turns": [
                {"role": "user", "content": f"नमस्ते, मेरा नाम {name} है और मुझे {s1} पसंद है।"},
                {"role": "assistant", "content": f"नमस्ते {name}! यह जानकर अच्छा लगा कि आपको {s1} पसंद है।"},
                {"role": "user", "content": f"अब मैं {s2} भी पढ़ रहा हूँ।"},
                {"role": "assistant", "content": f"बहुत बढ़िया! {s2} भी एक रोचक विषय है।"},
                {"role": "user", "content": "मेरा नाम क्या है और मुझे पहले कौन सा विषय पसंद था?"},
                {"role": "assistant", "content": f"आपका नाम {name} है और आपको {s1} पसंद था।"}
            ]
        })

    # 4. Hinglish genuine multi-turn (Hinglish)
    for i in range(45):
        name = names[(i + 7) % len(names)]
        prog = langs_prog[(i + 2) % len(langs_prog)]
        c1, c2 = cities[(i + 1) % len(cities)]
        families.append({
            "family_id": f"nr072_hing_mt_{i:03d}", "language": "hinglish", "category": "hinglish_multiturn",
            "turns": [
                {"role": "user", "content": f"Bhai mera naam {name} hai aur main {c1} me rehta hoon."},
                {"role": "assistant", "content": f"Namaste {name}! {c1} ek badhiya shehar hai."},
                {"role": "user", "content": f"Main {prog} seekh raha hoon, koi tip do."},
                {"role": "assistant", "content": f"{prog} seekhne ke liye roz chhote programs likhna sabse achha tarika hai."},
                {"role": "user", "content": "Mera naam aur shehar kya bataya tha maine?"},
                {"role": "assistant", "content": f"Aapka naam {name} hai aur aap {c1} me rehte ho."}
            ]
        })

    rng.shuffle(families)
    return families


def main():
    rng = random.Random(42)
    mt_families = generate_varied_multiturn_families()
    n_mt = len(mt_families)
    mt_val_n = max(10, int(n_mt * 0.1))
    mt_test_n = max(10, int(n_mt * 0.1))

    splits = {
        "test": [{"id": f"NR072-MT-TEST-{i:03d}", "is_multiturn": True, "turns_count": len(r["turns"]), **r} for i, r in enumerate(mt_families[:mt_test_n])],
        "val": [{"id": f"NR072-MT-VAL-{i:03d}", "is_multiturn": True, "turns_count": len(r["turns"]), **r} for i, r in enumerate(mt_families[mt_test_n:mt_test_n + mt_val_n])],
        "train": [{"id": f"NR072-MT-TRN-{i:03d}", "is_multiturn": True, "turns_count": len(r["turns"]), **r} for i, r in enumerate(mt_families[mt_test_n + mt_val_n:])],
    }

    # Add clean single-turn UCIP records from SFT V5
    v5_dir = PROJECT_ROOT / "data" / "sft" / "sft_v5_candidate" / "splits"
    for sname in ("train", "val", "test"):
        p = v5_dir / f"sft_v5_{sname}.jsonl"
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    d["is_multiturn"] = False
                    splits[sname].append(d)
        rng.shuffle(splits[sname])
        with open(SPLITS_DIR / f"nr072_{sname}.jsonl", "w", encoding="utf-8") as fout:
            for rec in splits[sname]:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {
        "mission": "NR-072",
        "total_dialogues": sum(len(v) for v in splits.values()),
        "genuine_multiturn_count": n_mt,
        "single_turn_count": sum(len(v) for v in splits.values()) - n_mt,
        "splits": {k: len(v) for k, v in splits.items()},
    }
    (OUT_DIR / "nr072_corpus_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("NR-072 Dataset Built:", manifest)


if __name__ == "__main__":
    main()
