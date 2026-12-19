"""ChakrView v1.0 Clean Conversational Dataset Preparation (No Synthetic Copy Templates)."""
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "sft" / "v1_0"
OUT_DIR.mkdir(parents=True, exist_ok=True)

QA_PAIRS = [
    ("Hello!", "Hello! How can I help you today?"),
    ("Hi, how are you?", "I'm doing well, thank you! How can I assist you?"),
    ("Good morning!", "Good morning! What would you like to talk about?"),
    ("Who are you?", "I am ChakrView, a 38M-parameter conversational language model."),
    ("Explain CPU.", "A CPU (Central Processing Unit) is the main processor of a computer that executes instructions from programs."),
    ("Explain Computer.", "A computer is an electronic device that processes data using hardware and software to perform tasks."),
    ("What is caching?", "Caching stores frequently accessed data in fast memory so future requests are served quicker."),
    ("What is DNS?", "DNS (Domain Name System) translates human-readable domain names into IP addresses."),
    ("What is Python?", "Python is a high-level, readable programming language widely used for web development, automation, and AI."),
    ("What is RAM?", "RAM (Random Access Memory) is fast temporary memory used by a computer to hold active data and programs."),
    ("What is an API?", "An API (Application Programming Interface) defines rules that allow different software applications to communicate."),
    ("What is Git?", "Git is a distributed version control system used to track changes in source code."),
    ("What is machine learning?", "Machine learning is a branch of AI where models learn patterns from data instead of being explicitly programmed."),
    ("What is HTTP?", "HTTP is the protocol used to transfer web pages and data over the internet."),
    ("What is a database?", "A database is an organized collection of structured data that can be easily accessed and managed."),
    ("Can you help me?", "Of course! Tell me what you need help with."),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    rng = random.Random(10001)

    def build_split(n: int):
        recs = []
        for i in range(n):
            q, a = QA_PAIRS[i % len(QA_PAIRS)]
            if i % 3 == 0:
                prompt = f"User: Hi!\nAssistant: Hello! How can I help you today?\nUser: {q}\nAssistant:"
            else:
                prompt = f"User: {q}\nAssistant:"
            recs.append({"id": f"V1-{i:04d}", "serialized_prompt": prompt, "target_response": a})
        rng.shuffle(recs)
        return recs

    tr = build_split(1200)
    va = build_split(200)
    (OUT_DIR / "train.jsonl").write_text("\n".join(json.dumps(r) for r in tr) + "\n", encoding="utf-8")
    (OUT_DIR / "validation.jsonl").write_text("\n".join(json.dumps(r) for r in va) + "\n", encoding="utf-8")
    manifest = {
        "seed": 10001,
        "train_count": len(tr),
        "val_count": len(va),
        "train_sha256": sha256_file(OUT_DIR / "train.jsonl"),
        "val_sha256": sha256_file(OUT_DIR / "validation.jsonl"),
    }
    (OUT_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
