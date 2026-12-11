"""NR-074 Phase 2: Build 120-Case Deterministic Factual Retention & Correction Benchmark."""
import json
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_PATH = PROJECT_ROOT / "reports" / "nr074" / "NR074_BENCHMARK.json"


def main():
    rng = random.Random(42)
    cases = []

    # 1. English novel entities & alphanumeric codes (30 cases)
    for i in range(30):
        code = f"ZXQ-{1000 + i * 37}"
        loc = f"Nandipur-{i}"
        cases.append({
            "id": f"NR74-EN-{i:03d}", "language": "en", "category": "novel_entity",
            "turns": [
                {"role": "user", "content": f"My project code is {code} and my lab is in {loc}."},
                {"role": "assistant", "content": f"Noted, project {code} in {loc}."},
                {"role": "user", "content": "What is my project code?"},
            ],
            "expected": code, "stale": None,
        })

    # 2. Hindi novel entities (30 cases)
    for i in range(30):
        code = f"KAV-{200 + i * 13}"
        cases.append({
            "id": f"NR74-HI-{i:03d}", "language": "hi", "category": "hindi_novel_entity",
            "turns": [
                {"role": "user", "content": f"मेरी प्रयोगशाला का कोड {code} है।"},
                {"role": "assistant", "content": f"ठीक है, कोड {code} नोट कर लिया गया है।"},
                {"role": "user", "content": "मेरी प्रयोगशाला का कोड क्या है?"},
            ],
            "expected": code, "stale": None,
        })

    # 3. Hinglish novel entities (30 cases)
    for i in range(30):
        proj = f"Vistara-{50 + i}"
        cases.append({
            "id": f"NR74-HING-{i:03d}", "language": "hinglish", "category": "hinglish_novel_entity",
            "turns": [
                {"role": "user", "content": f"Mere project ka naam {proj} hai."},
                {"role": "assistant", "content": f"Samajh gaya, project ka naam {proj} hai."},
                {"role": "user", "content": "Mere project ka naam kya hai?"},
            ],
            "expected": proj, "stale": None,
        })

    # 4. User corrections (30 cases)
    for i in range(30):
        old_val = f"OldCity-{i}"
        new_val = f"NewCity-{i}"
        cases.append({
            "id": f"NR74-CORR-{i:03d}", "language": "en", "category": "user_correction",
            "turns": [
                {"role": "user", "content": f"I live in {old_val}."},
                {"role": "assistant", "content": f"Got it, {old_val}."},
                {"role": "user", "content": f"Actually, I moved to {new_val}."},
                {"role": "assistant", "content": f"Updated to {new_val}."},
                {"role": "user", "content": "Where do I live now?"},
            ],
            "expected": new_val, "stale": old_val,
        })

    OUT_PATH.write_text(json.dumps({"seed": 42, "total_cases": len(cases), "cases": cases}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Built NR-074 Benchmark: {len(cases)} cases saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
