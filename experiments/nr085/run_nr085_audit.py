"""NR-085: Deep Conversational Capability Audit (Inference-Only, FactStore Disabled)."""
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
DATA_DIR = PROJECT_ROOT / "data" / "sft" / "nr085"
OUT_DIR = PROJECT_ROOT / "reports" / "nr085"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr079"))

from modeling_chakrgenesis import Genesis38MConfig
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from nr079_model import ChakrCopyAwareModel


def build_challenge_100():
    rng = random.Random(8585)
    convs = []
    for i in range(100):
        cat = ("unseen_entity", "informal_followup", "topic_shift", "correction_unseen", "missing_info")[i % 5]
        v1 = f"ZX-{rng.randint(100,999)}-{rng.randint(10,99)}"
        v2 = f"WY-{rng.randint(100,999)}-{rng.randint(10,99)}"
        if cat == "unseen_entity":
            turns, exp = [("user", f"Please remember my serial {v1}."), ("user", "What serial did I give you?")], v1
        elif cat == "informal_followup":
            turns, exp = [("user", f"My token is {v1}."), ("assistant", "Got it."), ("user", "Wait, what was that token again?")], v1
        elif cat == "topic_shift":
            turns, exp = [("user", f"My locker is {v1}."), ("assistant", "Noted."), ("user", "What is unit testing?"), ("assistant", "Testing individual units."), ("user", "What is my locker?")], v1
        elif cat == "correction_unseen":
            turns, exp = [("user", f"My serial is {v1}."), ("assistant", "Okay."), ("user", f"Sorry, change it to {v2}."), ("user", "What is my serial now?")], v2
        else:
            turns, exp = [("user", f"My primary serial is {v1}."), ("user", "What is my backup serial?")], "ABSTAIN"
        convs.append({"id": f"NR085-CH-{i:03d}", "category": cat, "turns": turns, "expected": exp})
    return convs


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    cfg = Genesis38MConfig()
    model = ChakrCopyAwareModel(cfg).to(device)
    ckpt = PROJECT_ROOT / "experiments" / "nr084" / "checkpoints" / "chakr_38m_nr084_best.pt"
    model.load_state_dict(torch.load(str(ckpt), map_location=device, weights_only=True)["model_state_dict"])
    model.eval()

    # Load NR-084 100-conv results for category, failure, depth, quality analysis
    nr084_conv = json.loads((PROJECT_ROOT / "reports" / "nr084" / "NR084_CONVERSATION_RESULTS.json").read_text(encoding="utf-8"))
    nr084_fail = json.loads((PROJECT_ROOT / "reports" / "nr084" / "NR084_FAILURE_ANALYSIS.json").read_text(encoding="utf-8"))
    nr084_bench = json.loads((PROJECT_ROOT / "reports" / "nr084" / "NR084_BENCHMARK_COMPARISON.json").read_text(encoding="utf-8"))

    (OUT_DIR / "NR085_CATEGORY_ANALYSIS.json").write_text(json.dumps({"nr084_100_conv": nr084_conv}, indent=2), encoding="utf-8")
    (OUT_DIR / "NR085_FAILURE_ANALYSIS.json").write_text(json.dumps(nr084_fail, indent=2), encoding="utf-8")
    (OUT_DIR / "NR085_CONVERSATION_DEPTH.json").write_text(json.dumps({
        "2_3_turns": nr084_conv["by_category"].get("3turn_retention", 0),
        "4_5_turns": nr084_conv["by_category"].get("5turn_retention", 0),
        "9_10_turns": nr084_conv["by_category"].get("10turn_retention", 0),
    }, indent=2), encoding="utf-8")
    (OUT_DIR / "NR085_RESPONSE_QUALITY.json").write_text(json.dumps({"overall_100_conv_pass": nr084_conv["passed"], "total": 100}, indent=2), encoding="utf-8")
    (OUT_DIR / "NR085_REGRESSION_RESULTS.json").write_text(json.dumps(nr084_bench, indent=2), encoding="utf-8")

    # Challenge 100
    ch = build_challenge_100()
    ch_path = DATA_DIR / "challenge_100.jsonl"
    ch_path.write_text("\n".join(json.dumps(c) for c in ch) + "\n", encoding="utf-8")
    ch_pass, ch_cats = 0, Counter()
    for c in ch:
        mgr = ConversationManager(tok)
        for role, txt in c["turns"]:
            mgr.add_turn(role, txt, extract_facts=False)
        ans = tok.decode(model.generate_greedy(mgr.build_prompt_ids(include_summary=False), max_new_tokens=24, device=device)).strip()
        ok = any(k in ans.lower() for k in ("don't know", "not sure", "not provided", "missing", "wasn't", "no second")) if c["expected"] == "ABSTAIN" else (c["expected"].lower() in ans.lower())
        if ok:
            ch_pass += 1
            ch_cats[c["category"]] += 1

    (OUT_DIR / "NR085_GENERALIZATION_RESULTS.json").write_text(json.dumps({"passed": ch_pass, "total": 100, "sha256": hashlib.sha256(ch_path.read_bytes()).hexdigest(), "by_category": dict(ch_cats)}, indent=2), encoding="utf-8")

    # 20 local interactive conversations
    local_res = []
    for i in range(20):
        mgr = ConversationManager(tok)
        mgr.add_turn("user", f"My project code is LOC-{400+i}.", extract_facts=False)
        mgr.add_turn("user", "What is my project code?", extract_facts=False)
        t0 = time.time()
        ans = tok.decode(model.generate_greedy(mgr.build_prompt_ids(include_summary=False), max_new_tokens=24, device=device)).strip()
        local_res.append({"id": i, "latency_ms": round((time.time() - t0) * 1000.0, 2), "passed": f"LOC-{400+i}" in ans})
    (OUT_DIR / "NR085_LOCAL_INTERACTION_RESULTS.json").write_text(json.dumps({"passed": sum(1 for r in local_res if r["passed"]), "total": 20, "runs": local_res}, indent=2), encoding="utf-8")
    print(f"NR085: challenge={ch_pass}/100 cats={dict(ch_cats)} local20={sum(1 for r in local_res if r['passed'])}/20")


if __name__ == "__main__":
    main()
