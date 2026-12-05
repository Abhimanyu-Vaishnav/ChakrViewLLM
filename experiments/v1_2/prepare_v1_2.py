"""ChakrView v1.2 Multi-Turn Conversational Dataset."""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "sft" / "v1_2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

QA = [
    ("Hello", "Hello! How can I help you today?"),
    ("Can you explain CPU", "A CPU (Central Processing Unit) is the brain of a computer that executes program instructions."),
    ("explain computer", "A computer is an electronic machine that processes data using hardware and software."),
    ("CPU kya hai", "CPU (Central Processing Unit) computer ka brain hota hai jo saare instructions execute karta hai."),
    ("Hello kaise ho chakrview", "Main bilkul theek hoon! Aap kaise hain? Main aapki kya madad kar sakta hoon?"),
    ("Tell me about chakrview", "ChakrView is a lightweight 38M-parameter conversational AI model built from scratch."),
    ("What is Python", "Python is a popular, easy-to-read programming language used for AI and web development."),
    ("What is RAM", "RAM is fast temporary memory that stores active programs and data."),
]

NAMES = ["Abhimanyu", "Aarav", "Priya", "Rohan", "Neha", "Vikram", "Ananya", "Kabir"]


def main():
    rng = random.Random(12001)
    records = []

    # Multi-turn chains (so history never bleeds into unrelated QA)
    for _ in range(2500):
        q1, a1 = rng.choice(QA)
        q2, a2 = rng.choice(QA)
        records.append({"prompt": f"User: {q1}\nAssistant: {a1}\nUser: {q2}\nAssistant:", "target": a2})
        records.append({"prompt": f"User: {q1}\nAssistant:", "target": a1})

    # Name memory in multi-turn
    for _ in range(1000):
        name = rng.choice(NAMES)
        q_pre, a_pre = rng.choice(QA)
        records.append({
            "prompt": f"User: {q_pre}\nAssistant: {a_pre}\nUser: My Name is {name}, and tell me about chakrview\nAssistant:",
            "target": f"Nice to meet you, {name}! ChakrView is a lightweight 38M conversational AI model built from scratch.",
        })
        records.append({
            "prompt": f"User: My Name is {name}, and tell me about chakrview\nAssistant: Nice to meet you, {name}! ChakrView is a lightweight 38M conversational AI model built from scratch.\nUser: What is my name\nAssistant:",
            "target": f"Your name is {name}.",
        })

    rng.shuffle(records)
    tr, va = records[:5400], records[5400:]
    (OUT_DIR / "train.jsonl").write_text("\n".join(json.dumps(r) for r in tr) + "\n", encoding="utf-8")
    (OUT_DIR / "validation.jsonl").write_text("\n".join(json.dumps(r) for r in va) + "\n", encoding="utf-8")
    print(json.dumps({"train": len(tr), "validation": len(va)}))


if __name__ == "__main__":
    main()
