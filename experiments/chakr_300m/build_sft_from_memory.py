"""Build an SFT JSONL dataset from ChakrView's verified memory & chat logs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MEM_DIR = ROOT / "memory"
OUT_PATH = MEM_DIR / "sft_self_train.jsonl"


def main():
    rows = []
    seen = set()

    learned = MEM_DIR / "learned_facts.jsonl"
    if learned.exists():
        for line in learned.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                q, a = d.get("q", "").strip(), d.get("a", "").strip()
                if q and a and q.lower() not in seen:
                    seen.add(q.lower())
                    rows.append({"prompt": q, "response": a, "source": "verified_web"})
            except Exception:
                pass

    fb = MEM_DIR / "rl_feedback.jsonl"
    if fb.exists():
        for line in fb.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                if d.get("rating", 0) > 0:
                    q, a = d.get("q", "").strip(), d.get("a", "").strip()
                    if q and a and q.lower() not in seen:
                        seen.add(q.lower())
                        rows.append({"prompt": q, "response": a, "source": "positive_feedback"})
            except Exception:
                pass

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} SFT examples to {OUT_PATH}")


if __name__ == "__main__":
    main()
