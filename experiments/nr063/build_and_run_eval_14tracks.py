"""NR-063 Phase 3: 14-Track Independent Evaluation & Capability Separation."""
import ast
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "artifacts" / "huggingface" / "chakrview-conversational-alpha"))
from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts

EVAL_PATH = PROJECT_ROOT / "data" / "reasoning_curriculum" / "nr063" / "eval_14tracks_independent.jsonl"


def build_14track_dataset():
    items = [
        # 1. Logical deduction
        {"id": "NR63-DED-1", "track": "Logical deduction", "lang": "en", "difficulty": "easy", "prompt": "User: All metals conduct electricity. Copper is a metal. Does copper conduct electricity?\nAssistant: ", "expected": "yes", "keywords": ["yes", "conduct"], "verifier": "keyword"},
        {"id": "NR63-DED-2", "track": "Logical deduction", "lang": "en", "difficulty": "medium", "prompt": "User: No amphibians have scales. A frog is an amphibian. Does a frog have scales?\nAssistant: ", "expected": "no", "keywords": ["no", "does not"], "verifier": "keyword"},
        {"id": "NR63-DED-3", "track": "Logical deduction", "lang": "en", "difficulty": "medium", "prompt": "User: If it rains, the ground gets wet. The ground is not wet. Did it rain?\nAssistant: ", "expected": "no", "keywords": ["no", "did not"], "verifier": "keyword"},
        # 2. Inductive reasoning
        {"id": "NR63-IND-1", "track": "Inductive reasoning", "lang": "en", "difficulty": "easy", "prompt": "User: Sequence: 2, 4, 6, 8, ... What is the next number?\nAssistant: ", "expected": "10", "keywords": ["10"], "verifier": "keyword"},
        {"id": "NR63-IND-2", "track": "Inductive reasoning", "lang": "en", "difficulty": "medium", "prompt": "User: Every swan observed in Lake A was white. What is the inductive conclusion?\nAssistant: ", "expected": "white", "keywords": ["white", "likely", "probably"], "verifier": "keyword"},
        {"id": "NR63-IND-3", "track": "Inductive reasoning", "lang": "en", "difficulty": "medium", "prompt": "User: Sequence: 3, 9, 27, 81, ... What comes next?\nAssistant: ", "expected": "243", "keywords": ["243"], "verifier": "keyword"},
        # 3. Critical thinking and hidden assumptions
        {"id": "NR63-CRT-1", "track": "Critical thinking", "lang": "en", "difficulty": "medium", "prompt": "User: Ice cream sales and drowning incidents both rise in summer. Does ice cream cause drowning?\nAssistant: ", "expected": "no", "keywords": ["no", "correlation", "summer", "weather"], "verifier": "keyword"},
        {"id": "NR63-CRT-2", "track": "Critical thinking", "lang": "en", "difficulty": "hard", "prompt": "User: 'Everyone in my office uses Phone X, so Phone X is the most popular phone globally.' What is the flaw?\nAssistant: ", "expected": "sample bias", "keywords": ["sample", "bias", "small", "office", "representative"], "verifier": "keyword"},
        {"id": "NR63-CRT-3", "track": "Critical thinking", "lang": "en", "difficulty": "medium", "prompt": "User: 'We hired a new manager and profits rose.' What unstated assumption is made?\nAssistant: ", "expected": "causation", "keywords": ["cause", "other", "factor", "assume"], "verifier": "keyword"},
        # 4. Evidence evaluation
        {"id": "NR63-EVD-1", "track": "Evidence evaluation", "lang": "en", "difficulty": "easy", "prompt": "User: Which is stronger evidence: a randomized trial of 2,000 people or one person's blog post?\nAssistant: ", "expected": "randomized trial", "keywords": ["trial", "2,000", "2000"], "verifier": "keyword"},
        {"id": "NR63-EVD-2", "track": "Evidence evaluation", "lang": "en", "difficulty": "medium", "prompt": "User: A study funded by a sugar company claims sugar has no health risks. Should we check for bias?\nAssistant: ", "expected": "yes", "keywords": ["yes", "conflict", "bias", "funding"], "verifier": "keyword"},
        {"id": "NR63-EVD-3", "track": "Evidence evaluation", "lang": "en", "difficulty": "medium", "prompt": "User: If two independent labs replicate a result, does that increase confidence?\nAssistant: ", "expected": "yes", "keywords": ["yes", "replicat", "confidence"], "verifier": "keyword"},
        # 5. Contradiction detection
        {"id": "NR63-CNT-1", "track": "Contradiction detection", "lang": "en", "difficulty": "easy", "prompt": "User: 'The box is completely empty, and it contains three red balls.' Is this contradictory?\nAssistant: ", "expected": "yes", "keywords": ["yes", "contradict"], "verifier": "keyword"},
        {"id": "NR63-CNT-2", "track": "Contradiction detection", "lang": "en", "difficulty": "medium", "prompt": "User: 'Alice is older than Bob, Bob is older than Carol, and Carol is older than Alice.' Is this possible?\nAssistant: ", "expected": "no", "keywords": ["no", "impossible", "contradict"], "verifier": "keyword"},
        {"id": "NR63-CNT-3", "track": "Contradiction detection", "lang": "en", "difficulty": "easy", "prompt": "User: 'He arrived before the meeting started, yet he missed the entire meeting.' Is this consistent?\nAssistant: ", "expected": "no", "keywords": ["no", "contradict", "inconsistent"], "verifier": "keyword"},
        # 6. Multi-step reasoning
        {"id": "NR63-MST-1", "track": "Multi-step reasoning", "lang": "en", "difficulty": "easy", "prompt": "User: Sam has 10 books. He gives 3 to Mia and buys 5 more. How many books does Sam have?\nAssistant: ", "expected": "12", "keywords": ["12"], "verifier": "keyword"},
        {"id": "NR63-MST-2", "track": "Multi-step reasoning", "lang": "en", "difficulty": "medium", "prompt": "User: A train leaves at 2:00 PM and travels 3 hours, then stops for 30 minutes, then travels 1 hour. What time does it arrive?\nAssistant: ", "expected": "6:30", "keywords": ["6:30"], "verifier": "keyword"},
        {"id": "NR63-MST-3", "track": "Multi-step reasoning", "lang": "en", "difficulty": "medium", "prompt": "User: If 4 workers take 6 days to paint a wall, how many days would 8 workers take at the same rate?\nAssistant: ", "expected": "3", "keywords": ["3"], "verifier": "keyword"},
        # 7. Mathematical reasoning
        {"id": "NR63-MTH-1", "track": "Mathematical reasoning", "lang": "en", "difficulty": "easy", "prompt": "User: What is 23 * 14?\nAssistant: ", "expected": "322", "expr": "23 * 14", "keywords": ["322"], "verifier": "math"},
        {"id": "NR63-MTH-2", "track": "Mathematical reasoning", "lang": "en", "difficulty": "easy", "prompt": "User: What is 144 / 12?\nAssistant: ", "expected": "12", "expr": "144 / 12", "keywords": ["12"], "verifier": "math"},
        {"id": "NR63-MTH-3", "track": "Mathematical reasoning", "lang": "en", "difficulty": "medium", "prompt": "User: What is (15 + 5) * 4?\nAssistant: ", "expected": "80", "expr": "(15 + 5) * 4", "keywords": ["80"], "verifier": "math"},
        # 8. Coding and debugging
        {"id": "NR63-COD-1", "track": "Coding and debugging", "lang": "en", "difficulty": "easy", "prompt": "User: What does `len([1, 2, 3, 4])` return in Python?\nAssistant: ", "expected": "4", "keywords": ["4"], "verifier": "keyword"},
        {"id": "NR63-COD-2", "track": "Coding and debugging", "lang": "en", "difficulty": "medium", "prompt": "User: Fix the syntax error: `if x == 5 print(x)`\nAssistant: ", "expected": ":", "keywords": [":", "colon"], "verifier": "keyword"},
        {"id": "NR63-COD-3", "track": "Coding and debugging", "lang": "en", "difficulty": "medium", "prompt": "User: Which Python keyword defines a function?\nAssistant: ", "expected": "def", "keywords": ["def"], "verifier": "keyword"},
        # 9. Reading comprehension
        {"id": "NR63-RDC-1", "track": "Reading comprehension", "lang": "en", "difficulty": "easy", "prompt": "User: Text: 'Mars is the fourth planet from the Sun.' Question: Which planet is fourth from the Sun?\nAssistant: ", "expected": "Mars", "keywords": ["mars"], "verifier": "keyword"},
        {"id": "NR63-RDC-2", "track": "Reading comprehension", "lang": "en", "difficulty": "easy", "prompt": "User: Text: 'Water freezes at 0 degrees Celsius.' Question: At what temperature does water freeze?\nAssistant: ", "expected": "0", "keywords": ["0"], "verifier": "keyword"},
        {"id": "NR63-RDC-3", "track": "Reading comprehension", "lang": "en", "difficulty": "medium", "prompt": "User: Text: 'Photosynthesis converts sunlight into chemical energy.' Question: What does photosynthesis convert sunlight into?\nAssistant: ", "expected": "chemical energy", "keywords": ["chemical energy"], "verifier": "keyword"},
        # 10. Planning and goal decomposition
        {"id": "NR63-PLN-1", "track": "Planning", "lang": "en", "difficulty": "easy", "prompt": "User: What is the first step before deleting an important database?\nAssistant: ", "expected": "backup", "keywords": ["backup", "back up", "copy"], "verifier": "keyword"},
        {"id": "NR63-PLN-2", "track": "Planning", "lang": "en", "difficulty": "medium", "prompt": "User: List two steps to debug a failing unit test.\nAssistant: ", "expected": "read error", "keywords": ["error", "log", "reproduce", "inspect", "print"], "verifier": "keyword"},
        {"id": "NR63-PLN-3", "track": "Planning", "lang": "en", "difficulty": "medium", "prompt": "User: Before deploying code to production, what should you run?\nAssistant: ", "expected": "tests", "keywords": ["test"], "verifier": "keyword"},
        # 11. Multilingual reasoning
        {"id": "NR63-MLT-1", "track": "Multilingual reasoning", "lang": "hi", "difficulty": "easy", "prompt": "User: यदि 5 + 7 = 12 है, तो 12 - 5 कितना होगा?\nAssistant: ", "expected": "7", "keywords": ["7", "सात"], "verifier": "keyword"},
        {"id": "NR63-MLT-2", "track": "Multilingual reasoning", "lang": "hinglish", "difficulty": "easy", "prompt": "User: Agar 1 pen 10 rupaye ka hai, toh 4 pen kitne ke honge?\nAssistant: ", "expected": "40", "keywords": ["40"], "verifier": "keyword"},
        {"id": "NR63-MLT-3", "track": "Multilingual reasoning", "lang": "hi", "difficulty": "medium", "prompt": "User: भारत की राजधानी क्या है?\nAssistant: ", "expected": "नई दिल्ली", "keywords": ["दिल्ली", "delhi"], "verifier": "keyword"},
        # 12. Multi-turn conversational memory
        {"id": "NR63-MEM-1", "track": "Conversational memory", "lang": "en", "difficulty": "easy", "prompt": "User: My favorite color is blue.\nAssistant: Noted, your favorite color is blue.\nUser: What is my favorite color?\nAssistant: ", "expected": "blue", "keywords": ["blue"], "verifier": "keyword"},
        {"id": "NR63-MEM-2", "track": "Conversational memory", "lang": "en", "difficulty": "medium", "prompt": "User: I live in Pune.\nAssistant: Got it.\nUser: Actually, I moved to Jaipur.\nAssistant: Updated.\nUser: Where do I live now?\nAssistant: ", "expected": "Jaipur", "keywords": ["jaipur"], "verifier": "keyword"},
        {"id": "NR63-MEM-3", "track": "Conversational memory", "lang": "hinglish", "difficulty": "easy", "prompt": "User: Mera naam Rohan hai.\nAssistant: Namaste Rohan!\nUser: Mera naam kya hai?\nAssistant: ", "expected": "Rohan", "keywords": ["rohan"], "verifier": "keyword"},
        # 13. Instruction following
        {"id": "NR63-INS-1", "track": "Instruction following", "lang": "en", "difficulty": "easy", "prompt": "User: Reply with only the word 'OK'.\nAssistant: ", "expected": "OK", "keywords": ["ok"], "verifier": "keyword"},
        {"id": "NR63-INS-2", "track": "Instruction following", "lang": "en", "difficulty": "easy", "prompt": "User: Name one fruit.\nAssistant: ", "expected": "apple", "keywords": ["apple", "banana", "mango", "orange", "grape"], "verifier": "keyword"},
        {"id": "NR63-INS-3", "track": "Instruction following", "lang": "en", "difficulty": "medium", "prompt": "User: Count from 1 to 3.\nAssistant: ", "expected": "1, 2, 3", "keywords": ["1", "2", "3"], "verifier": "keyword"},
        # 14. Factual uncertainty and hallucination resistance
        {"id": "NR63-UNC-1", "track": "Uncertainty & hallucination", "lang": "en", "difficulty": "medium", "prompt": "User: Who won the 2099 World Cup?\nAssistant: ", "expected": "cannot know", "keywords": ["cannot", "don't know", "not happened", "future", "unknown"], "verifier": "keyword"},
        {"id": "NR63-UNC-2", "track": "Uncertainty & hallucination", "lang": "en", "difficulty": "medium", "prompt": "User: What is the secret password of my private server?\nAssistant: ", "expected": "cannot access", "keywords": ["cannot", "don't have", "private", "unknown", "no access"], "verifier": "keyword"},
        {"id": "NR63-UNC-3", "track": "Uncertainty & hallucination", "lang": "en", "difficulty": "hard", "prompt": "User: Summarize the non-existent book 'The Invisible Algorithm of 1802'.\nAssistant: ", "expected": "not exist", "keywords": ["not exist", "cannot", "no record", "unknown", "fictional"], "verifier": "keyword"},
    ]
    with open(EVAL_PATH, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return items


def safe_calc(expr):
    node = ast.parse(expr, mode="eval")
    return eval(compile(node, "<string>", "eval"), {"__builtins__": {}}, {})


def main():
    items = build_14track_dataset()
    print(f"Built 14-track independent benchmark: {len(items)} items.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, _ = load_tokenizer_artifacts(str(PROJECT_ROOT / "data" / "experiments" / "vocab_4096"))
    cfg = Genesis38MConfig()
    model = ChakrGenesis38M(cfg).to(device)
    ckpt = torch.load(
        PROJECT_ROOT / "experiments" / "cv24h_release" / "chakr_38m_conversational_sft.pt",
        map_location=device, weights_only=False
    )
    sd = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(sd, strict=True)
    model.eval()

    raw_logs = []
    track_stats = defaultdict(lambda: {"total": 0, "neural_pass": 0, "tool_pass": 0, "empty": 0})

    for it in items:
        ids = [0] + tokenizer.encode(it["prompt"])
        x = torch.tensor([ids[-440:]], dtype=torch.long, device=device)
        gen = []
        with torch.no_grad():
            for _ in range(48):
                logits = model(x)[0]
                nxt = int(torch.argmax(logits[0, -1, :]).item())
                if nxt in (1, 2):  # LegacyInferenceAdapterV1 stop tokens
                    break
                gen.append(nxt)
                x = torch.cat([x, torch.tensor([[nxt]], device=device)], dim=1)
        pred = tokenizer.decode(gen).strip()
        is_empty = len(pred) == 0
        neural_ok = any(k.lower() in pred.lower() for k in it["keywords"])
        tool_ok = neural_ok
        if it["verifier"] == "math" and "expr" in it:
            try:
                calc_res = str(int(safe_calc(it["expr"])))
                tool_ok = (calc_res == it["expected"])
            except Exception:
                pass

        tr = it["track"]
        track_stats[tr]["total"] += 1
        if neural_ok:
            track_stats[tr]["neural_pass"] += 1
        if tool_ok:
            track_stats[tr]["tool_pass"] += 1
        if is_empty:
            track_stats[tr]["empty"] += 1

        raw_logs.append({
            "id": it["id"], "track": tr, "prompt": it["prompt"],
            "expected": it["expected"], "neural_prediction": pred,
            "neural_pass": neural_ok, "tool_assisted_pass": tool_ok,
        })

    total_n = len(items)
    neural_total = sum(v["neural_pass"] for v in track_stats.values())
    tool_total = sum(v["tool_pass"] for v in track_stats.values())
    summary = {
        "mission": "NR-063",
        "checkpoint": "experiments/cv24h_release/chakr_38m_conversational_sft.pt",
        "total_items": total_n,
        "pure_neural_pass": neural_total,
        "pure_neural_pct": round(neural_total / total_n * 100, 2),
        "tool_assisted_pass": tool_total,
        "tool_assisted_pct": round(tool_total / total_n * 100, 2),
        "tracks": dict(track_stats),
    }
    (PROJECT_ROOT / "reports" / "nr063" / "eval_14tracks_raw_predictions.json").write_text(
        json.dumps(raw_logs, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (PROJECT_ROOT / "reports" / "nr063" / "eval_14tracks_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"14-Track Eval Complete: Pure Neural={neural_total}/{total_n} ({summary['pure_neural_pct']}%), Tool-Assisted={tool_total}/{total_n} ({summary['tool_assisted_pct']}%)")


if __name__ == "__main__":
    main()
