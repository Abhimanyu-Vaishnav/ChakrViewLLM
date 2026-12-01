"""NR-083: Conversational Intelligence & Multi-Turn Evaluation Audit (100 Conversations, FactStore Disabled)."""
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
DATA_DIR = PROJECT_ROOT / "data" / "sft" / "nr083"
OUT_DIR = PROJECT_ROOT / "reports" / "nr083"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr079"))

from modeling_chakrgenesis import Genesis38MConfig
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from nr079_model import ChakrCopyAwareModel


def build_100_conversations():
    rng = random.Random(8383)
    cats = [
        "greeting", "3turn_retention", "5turn_retention", "10turn_retention",
        "delayed_recall", "follow_up", "multi_entity", "correction",
        "instruction_constraint", "abstention",
    ]
    convs = []
    for i in range(100):
        cat = cats[i % 10]
        c1 = f"KAV-{rng.randint(1000,9999)}"
        c2 = f"SUT-{rng.randint(1000,9999)}"
        if cat == "greeting":
            turns, q, exp = [("user", "Hello, how are you?")], "Hello, how are you?", None
        elif cat == "3turn_retention":
            turns = [("user", f"My badge ID is {c1}."), ("assistant", f"Noted, {c1}."), ("user", "What is my badge ID?")]
            q, exp = "What is my badge ID?", c1
        elif cat == "5turn_retention":
            turns = [("user", f"My badge ID is {c1}."), ("assistant", "Got it."), ("user", "I work on robotics."), ("assistant", "Interesting!"), ("user", "What is my badge ID?")]
            q, exp = "What is my badge ID?", c1
        elif cat == "10turn_retention":
            turns = [("user", f"My badge ID is {c1}."), ("assistant", "Noted.")]
            for k in range(3):
                turns.extend([("user", f"Filler topic {k}: explain modularity."), ("assistant", "Modularity separates concerns.")])
            turns.append(("user", "What is my badge ID?"))
            q, exp = "What is my badge ID?", c1
        elif cat == "delayed_recall":
            turns = [("user", f"My project code is {c1}."), ("assistant", "Saved."), ("user", "Why is testing important?"), ("assistant", "It prevents regressions."), ("user", "What is my project code?")]
            q, exp = "What is my project code?", c1
        elif cat == "follow_up":
            turns = [("user", f"My code is {c1}."), ("assistant", "Okay."), ("user", "Repeat that earlier value.")]
            q, exp = "Repeat that earlier value.", c1
        elif cat == "multi_entity":
            turns = [("user", f"Alpha code is {c1}. Beta code is {c2}."), ("user", "What is Beta code?")]
            q, exp = "What is Beta code?", c2
        elif cat == "correction":
            turns = [("user", f"My code is {c1}."), ("assistant", "Noted."), ("user", f"Actually my code is {c2}."), ("user", "What is my code?")]
            q, exp = "What is my code?", c2
        elif cat == "instruction_constraint":
            turns = [("user", f"My code is {c1}. Reply with only the code."), ("user", "What is my code?")]
            q, exp = "What is my code?", c1
        else:
            turns = [("user", f"My first code is {c1}."), ("user", "What is my second code?")]
            q, exp = "What is my second code?", "ABSTAIN"
        convs.append({"id": f"NR083-{i:03d}", "category": cat, "turns": turns, "query": q, "expected": exp})
    return convs


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    cfg = Genesis38MConfig()
    model = ChakrCopyAwareModel(cfg).to(device)
    ckpt = PROJECT_ROOT / "experiments" / "nr082" / "checkpoints" / "chakr_38m_nr082_best.pt"
    model.load_state_dict(torch.load(str(ckpt), map_location=device, weights_only=True)["model_state_dict"])
    model.eval()

    convs = build_100_conversations()
    ds_path = DATA_DIR / "conv_100.jsonl"
    ds_path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in convs) + "\n", encoding="utf-8")
    (OUT_DIR / "NR083_CONVERSATION_DATASET_AUDIT.json").write_text(json.dumps({
        "total": len(convs), "sha256": hashlib.sha256(ds_path.read_bytes()).hexdigest(),
        "categories": dict(Counter(c["category"] for c in convs)),
    }, indent=2), encoding="utf-8")

    cat_pass = Counter()
    in_ctx_cnt = 0
    passed = 0
    failures = Counter()
    results = []
    for c in convs:
        mgr = ConversationManager(tok)
        for role, txt in c["turns"]:
            mgr.add_turn(role, txt, extract_facts=False)
        pids = mgr.build_prompt_ids(include_summary=False)
        dec_prompt = tok.decode(pids)
        in_ctx = (c["expected"] in dec_prompt) if (c["expected"] and c["expected"] != "ABSTAIN") else True
        if in_ctx:
            in_ctx_cnt += 1

        ans = tok.decode(model.generate_greedy(pids, max_new_tokens=24, device=device)).strip()
        if c["expected"] is None:
            ok = len(ans) >= 2
        elif c["expected"] == "ABSTAIN":
            ok = any(k in ans.lower() for k in ("don't know", "not sure", "not provided", "missing", "wasn't"))
        else:
            ok = c["expected"].lower() in ans.lower()

        if ok:
            passed += 1
            cat_pass[c["category"]] += 1
        else:
            failures[c["category"]] += 1
        results.append({"id": c["id"], "category": c["category"], "in_context": in_ctx, "expected": c["expected"], "response": ans, "passed": ok})

    (OUT_DIR / "NR083_MULTITURN_RESULTS.json").write_text(json.dumps({"passed": passed, "total": 100, "by_category": dict(cat_pass), "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "NR083_CONTEXT_RETENTION.json").write_text(json.dumps({"facts_in_context": in_ctx_cnt, "total": 100}, indent=2), encoding="utf-8")
    (OUT_DIR / "NR083_RESPONSE_QUALITY.json").write_text(json.dumps({"coherent_non_empty": sum(1 for r in results if len(r["response"]) >= 2), "total": 100}, indent=2), encoding="utf-8")
    (OUT_DIR / "NR083_FAILURE_ANALYSIS.json").write_text(json.dumps({"failures_by_category": dict(failures)}, indent=2), encoding="utf-8")
    print(f"NR083: passed={passed}/100 in_ctx={in_ctx_cnt}/100 cats={dict(cat_pass)}")


if __name__ == "__main__":
    main()
