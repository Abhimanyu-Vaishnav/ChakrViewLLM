"""Mission 1000 (WS4): Build ConversationManager-Aligned High-Density Conversational Dataset."""
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DATA = PROJECT_ROOT / "data" / "sft" / "mission_1000"
OUT_REP = PROJECT_ROOT / "reports" / "mission_1000"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_REP.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))

from conversation_manager import ConversationManager
from tokenization_chakrview import load_tokenizer_artifacts


def serialize_with_cm(tok, turns):
    """Use the exact production ConversationManager._format_turns serializer."""
    mgr = ConversationManager(tok)
    return mgr._format_turns(turns[:-1], "") + "\nAssistant:"


def make_synthetic_copy_records(seed=42):
    rng = random.Random(seed)
    recs = []
    prefixes = ["PRJ", "CV", "NR", "SYS", "LAB", "DOC", "KEY", "ID"]
    names_en = ["Alice", "Bob", "Charlie", "Diana", "Ethan", "Fiona", "Grace", "Henry"]
    names_hi = ["अमित", "राहुल", "प्रिया", "नेहा", "रोहन", "अंजलि", "विकास", "पूजा"]
    cities = ["Jaipur", "Pune", "Kochi", "Indore", "Bhopal", "Surat", "जयपुर", "पुणे"]
    fillers = [
        ("What is modular software design?", "Modular design splits a system into independent, testable components."),
        ("Why is unit testing useful?", "Unit testing catches regressions early and documents expected behavior."),
        ("Explain caching briefly.", "Caching stores frequently accessed data in fast memory to reduce latency."),
    ]

    for i in range(600):
        fam = f"m1000_copy_{i:04d}"
        code1 = f"{rng.choice(prefixes)}-{rng.randint(100,999)}_{rng.randint(10,99)}"
        code2 = f"{rng.choice(prefixes)}-{rng.randint(100,999)}_{rng.randint(10,99)}"
        name1 = f"{rng.choice(names_en)}_{rng.randint(10,99)}"
        name2 = f"{rng.choice(names_hi)}_{rng.randint(10,99)}"
        city = f"{rng.choice(cities)}_{rng.randint(10,99)}"
        mode = i % 6

        if mode == 0:  # Immediate EN copy
            turns = [{"role": "user", "content": f"My project code is {code1}."}, {"role": "user", "content": "What is my project code?"}, {"role": "assistant", "content": code1}]
            lang, cat = "en", "immediate_copy"
        elif mode == 1:  # Delayed EN recall with filler
            f_u, f_a = rng.choice(fillers)
            turns = [{"role": "user", "content": f"My project code is {code1}."}, {"role": "assistant", "content": f"Noted, {code1}."}, {"role": "user", "content": f_u}, {"role": "assistant", "content": f_a}, {"role": "user", "content": "What is my project code?"}, {"role": "assistant", "content": code1}]
            lang, cat = "en", "delayed_recall"
        elif mode == 2:  # Multi-entity EN
            turns = [{"role": "user", "content": f"Project A code is {code1}. Project B code is {code2}."}, {"role": "assistant", "content": "Recorded both project codes."}, {"role": "user", "content": "What is Project B code?"}, {"role": "assistant", "content": code2}]
            lang, cat = "en", "multi_entity"
        elif mode == 3:  # Correction EN
            turns = [{"role": "user", "content": f"My name is {name1}."}, {"role": "assistant", "content": f"Hello {name1}."}, {"role": "user", "content": f"Actually my name is {code1}."}, {"role": "assistant", "content": f"Updated to {code1}."}, {"role": "user", "content": "What is my name?"}, {"role": "assistant", "content": code1}]
            lang, cat = "en", "correction"
        elif mode == 4:  # Hindi copy & correction
            turns = [{"role": "user", "content": f"मेरा नाम {name2} है।"}, {"role": "assistant", "content": f"नमस्ते {name2}।"}, {"role": "user", "content": "मेरा नाम क्या है?"}, {"role": "assistant", "content": name2}]
            lang, cat = "hi", "immediate_copy"
        else:  # Hinglish copy
            turns = [{"role": "user", "content": f"Mera shehar {city} hai."}, {"role": "assistant", "content": f"Theek hai, {city}."}, {"role": "user", "content": "Mera shehar kya hai?"}, {"role": "assistant", "content": city}]
            lang, cat = "hinglish", "immediate_copy"

        recs.append({"id": f"M1000-SYN-{i:04d}", "family_id": fam, "source": "mission_1000_aligned", "language": lang, "category": cat, "turns": turns, "target_response": turns[-1]["content"]})

    # Add 200 explicit abstention records
    for j in range(200):
        fam = f"m1000_abs_{j:04d}"
        code1 = f"{rng.choice(prefixes)}-{rng.randint(100,999)}"
        lang = ("en", "hi", "hinglish")[j % 3]
        if lang == "en":
            turns = [{"role": "user", "content": f"My first project code is {code1}."}, {"role": "user", "content": "What is my second project code?"}, {"role": "assistant", "content": "I don't know; you have not provided a second project code."}]
        elif lang == "hi":
            turns = [{"role": "user", "content": f"मेरा पहला कोड {code1} है।"}, {"role": "user", "content": "मेरा दूसरा कोड क्या है?"}, {"role": "assistant", "content": "मुझे नहीं पता; आपने दूसरा कोड नहीं बताया है।"}]
        else:
            turns = [{"role": "user", "content": f"Mera pehla code {code1} hai."}, {"role": "user", "content": "Mera doosra code kya hai?"}, {"role": "assistant", "content": "Mujhe pata nahi; aapne doosra code nahi bataya hai."}]
        recs.append({"id": f"M1000-ABS-{j:04d}", "family_id": fam, "source": "mission_1000_aligned", "language": lang, "category": "abstention", "turns": turns, "target_response": turns[-1]["content"]})

    return recs


def main():
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    syn = make_synthetic_copy_records(42)
    # Include 400 general conversational records from nr077_1_1
    base_recs = [json.loads(l) for l in (PROJECT_ROOT / "data" / "sft" / "nr077_1_1" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:400]
    for r in base_recs:
        r["language"] = r.get("verified_language", r.get("language", "en"))

    all_recs = syn + base_recs
    by_fam = defaultdict(list)
    for r in all_recs:
        r["serialized_prompt"] = serialize_with_cm(tok, r["turns"])
        by_fam[r["family_id"]].append(r)

    fams = sorted(by_fam.keys())
    random.Random(42).shuffle(fams)
    n_tr = int(0.8 * len(fams))
    n_va = int(0.1 * len(fams))
    splits = {"train": [], "validation": [], "test": []}
    for idx, f in enumerate(fams):
        tgt = "train" if idx < n_tr else ("validation" if idx < n_tr + n_va else "test")
        splits[tgt].extend(by_fam[f])

    for sname, recs in splits.items():
        (OUT_DATA / f"{sname}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")

    manifest = {
        "mission": "mission_1000",
        "total_records": len(all_recs),
        "splits": {k: len(v) for k, v in splits.items()},
        "targeted_copy_abs_pct": round(100.0 * len(syn) / len(all_recs), 2),
        "languages": dict(Counter(r["language"] for r in all_recs)),
    }
    (OUT_DATA / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"M1000_DATA: total={len(all_recs)} splits={manifest['splits']} targeted_pct={manifest['targeted_copy_abs_pct']}%")


if __name__ == "__main__":
    main()
