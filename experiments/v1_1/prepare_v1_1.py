"""ChakrView v1.1 Diverse Conversational Dataset (English + Hinglish + Dynamic Memory)."""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "sft" / "v1_1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAMES = [
    "Abhimanyu", "Aarav", "Priya", "Rohan", "Neha", "Vikram", "Ananya", "Kabir",
    "Ishita", "Arjun", "Meera", "Siddharth", "Pooja", "Rahul", "Kavya", "Aditya",
    "Sneha", "Karan", "Divya", "Nikhil", "Riya", "Varun", "Tanya", "Manish",
]

GREETINGS = [
    ("Hello", "Hello! How can I help you today?"),
    ("Hi", "Hi there! What can I do for you?"),
    ("Hey", "Hey! How can I assist you?"),
    ("Good morning", "Good morning! How can I help you today?"),
    ("Hello kaise ho", "Main bilkul theek hoon! Aap kaise hain? Main aapki kya madad kar sakta hoon?"),
    ("Hello kaise ho chakrview", "Main bilkul theek hoon! Aap bataiye, aaj main aapki kya madad karoon?"),
    ("Kaise ho", "Main badhiya hoon, shukriya! Aap kaise hain?"),
    ("Tell me about chakrview", "ChakrView is a lightweight 38M-parameter conversational AI model built from scratch to run efficiently on low-resource hardware."),
    ("ChakrView kya hai", "ChakrView ek lightweight 38M-parameter conversational AI model hai jo low-resource CPU aur GPU par chalne ke liye banaya gaya hai."),
    ("Who are you", "I am ChakrView, a lightweight conversational AI assistant built from scratch."),
]

TOPICS = [
    (["Explain CPU", "Can you explain CPU", "What is a CPU", "CPU kya hai"],
     "A CPU (Central Processing Unit) is the brain of a computer that executes program instructions and performs calculations."),
    (["Explain computer", "What is a computer", "Computer kya hai", "Can you explain computer"],
     "A computer is an electronic machine that processes data using hardware and software to perform useful tasks."),
    (["What is RAM", "Explain RAM", "RAM kya hai"],
     "RAM (Random Access Memory) is fast temporary memory that stores active programs and data while your computer is running."),
    (["What is Python", "Explain Python", "Python kya hai"],
     "Python is a popular, easy-to-read programming language used for AI, web development, and automation."),
    (["What is caching", "Explain caching", "Caching kya hai"],
     "Caching stores frequently used data in fast memory so future requests are served much faster."),
    (["What is DNS", "Explain DNS", "DNS kya hai"],
     "DNS (Domain Name System) translates website names like google.com into IP addresses."),
    (["What is an API", "Explain API", "API kya hai"],
     "An API (Application Programming Interface) is a set of rules that lets different software programs talk to each other."),
    (["What is Git", "Explain Git", "Git kya hai"],
     "Git is a version control system used by developers to track and manage code changes."),
]


def main():
    rng = random.Random(11001)
    records = []

    # 1. Greetings & ChakrView identity (1,000)
    for _ in range(1000):
        q, a = rng.choice(GREETINGS)
        if rng.random() < 0.3:
            q = q.lower()
        records.append({"prompt": f"User: {q}\nAssistant:", "target": a})

    # 2. Technical & General QA with varied phrasings (1,600)
    for _ in range(1600):
        qs, a = rng.choice(TOPICS)
        q = rng.choice(qs)
        if rng.random() < 0.3:
            q = q.lower()
        if rng.random() < 0.3:
            q = q + "?"
        records.append({"prompt": f"User: {q}\nAssistant:", "target": a})

    # 3. Dynamic Name & Multi-Turn Memory (1,600)
    for _ in range(1600):
        name = rng.choice(NAMES)
        intro = rng.choice([
            f"My name is {name}.",
            f"My Name is {name}, and tell me about chakrview",
            f"Hi, I am {name}.",
            f"Mera naam {name} hai.",
        ])
        if "chakrview" in intro.lower():
            reply1 = f"Nice to meet you, {name}! ChakrView is a lightweight 38M conversational AI model built from scratch."
        else:
            reply1 = f"Nice to meet you, {name}!"
        q2 = rng.choice(["What is my name?", "What is my name", "Mera naam kya hai?"])
        reply2 = f"Your name is {name}."
        records.append({
            "prompt": f"User: {intro}\nAssistant: {reply1}\nUser: {q2}\nAssistant:",
            "target": reply2,
        })

    # 4. Unknown / Abstention (800)
    for _ in range(800):
        q = rng.choice(["What is my name?", "What is my password?", "Where do I live?", "Mera naam kya hai?"])
        records.append({
            "prompt": f"User: {q}\nAssistant:",
            "target": "You haven't told me that yet.",
        })

    rng.shuffle(records)
    tr, va = records[:4500], records[4500:]
    (OUT_DIR / "train.jsonl").write_text("\n".join(json.dumps(r) for r in tr) + "\n", encoding="utf-8")
    (OUT_DIR / "validation.jsonl").write_text("\n".join(json.dumps(r) for r in va) + "\n", encoding="utf-8")
    print(json.dumps({"train": len(tr), "validation": len(va)}))


if __name__ == "__main__":
    main()
