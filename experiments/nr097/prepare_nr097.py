"""NR-097: Generalizable Copy Supervision Dataset Builder (Preparation Only)."""
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DATA = PROJECT_ROOT / "data" / "sft" / "nr097"
OUT_REP = PROJECT_ROOT / "reports" / "nr097"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_REP.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))

from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager


def make_comp_records(tok, n, prefixes, nouns, seed, forbidden):
    rng = random.Random(seed)
    recs = []
    for i in range(n):
        noun = nouns[i % len(nouns)]
        while True:
            c1 = f"{rng.choice(prefixes)}-{rng.randint(1000,9999)}"
            c2 = f"{rng.choice(prefixes)}-{rng.randint(1000,9999)}"
            if c1 not in forbidden and c2 not in forbidden:
                break
        mode = i % 5
        if mode == 0:
            turns = [{"role": "user", "content": f"My {noun} is {c1}."}, {"role": "user", "content": f"What is my {noun}?"}, {"role": "assistant", "content": c1}]
            cat = "immediate_copy"
        elif mode == 1:
            turns = [{"role": "user", "content": f"Save my {noun} {c1}."}, {"role": "assistant", "content": "Saved."}, {"role": "user", "content": "What is caching?"}, {"role": "assistant", "content": "Fast memory."}, {"role": "user", "content": f"What {noun} did I save?"}, {"role": "assistant", "content": c1}]
            cat = "delayed_recall"
        elif mode == 2:
            turns = [{"role": "user", "content": f"My {noun} is {c1}."}, {"role": "assistant", "content": "Okay."}, {"role": "user", "content": f"Actually, update my {noun} to {c2}."}, {"role": "user", "content": f"What is my current {noun}?"}, {"role": "assistant", "content": c2}]
            cat = "correction"
        elif mode == 3:
            turns = [{"role": "user", "content": f"Primary {noun} is {c1}. Secondary {noun} is {c2}."}, {"role": "user", "content": f"What is my secondary {noun}?"}, {"role": "assistant", "content": c2}]
            cat = "multi_entity"
        else:
            turns = [{"role": "user", "content": f"Primary {noun} is {c1}."}, {"role": "user", "content": f"What is my backup {noun}?"}, {"role": "assistant", "content": "I don't know; no backup value was provided."}]
            cat = "abstention"
        mgr = ConversationManager(tok)
        ser = mgr._format_turns(turns[:-1], "") + "\nAssistant:"
        recs.append({"id": f"NR097-{seed}-{i:04d}", "category": cat, "serialized_prompt": ser, "target_response": turns[-1]["content"]})
    return recs


def main():
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    nr093 = {json.loads(l)["expected"] for l in (PROJECT_ROOT / "data" / "sft" / "nr093" / "challenge_200.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    forbidden = {x for x in nr093 if x}

    tr_prefixes = ["PRJ", "SYS", "LAB", "DOC", "KEY", "ID", "TAG", "REF", "TKT", "AB", "KL", "TM", "VN", "XQ"]
    te_prefixes = ["HZ", "CR", "PL", "WD"]
    tr_nouns = ["locker", "serial", "token", "ticket", "key", "pin", "passcode", "reference", "voucher", "cabinet"]
    te_nouns = ["vault", "badge", "safe", "permit"]

    replay_tr = [json.loads(l) for l in (PROJECT_ROOT / "data" / "sft" / "nr084" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:2400]
    comp_tr = make_comp_records(tok, 5600, tr_prefixes, tr_nouns, 9701, forbidden)
    train_all = replay_tr + comp_tr
    random.Random(9797).shuffle(train_all)

    val_all = make_comp_records(tok, 1000, tr_prefixes, tr_nouns, 9702, forbidden)
    test_all = make_comp_records(tok, 1000, te_prefixes, te_nouns, 9703, forbidden)

    for name, items in [("train", train_all), ("validation", val_all), ("test", test_all)]:
        (OUT_DATA / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in items) + "\n", encoding="utf-8")

    manifest = {
        "train": len(train_all), "validation": len(val_all), "test": len(test_all),
        "replay_pct": 30.0, "compositional_pct": 70.0,
        "heldout_test_prefixes": te_prefixes, "heldout_test_nouns": te_nouns,
        "train_sha256": hashlib.sha256((OUT_DATA / "train.jsonl").read_bytes()).hexdigest(),
    }
    (OUT_DATA / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"NR097_PREP: train={len(train_all)} val={len(val_all)} test={len(test_all)}")


if __name__ == "__main__":
    main()
