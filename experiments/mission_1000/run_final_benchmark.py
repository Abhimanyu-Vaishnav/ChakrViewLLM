"""Mission 1000 (WS6-7): 200-Case Locked Neural-Only Benchmark (FactStore Disabled)."""
import json
import random
import sys
import time
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DIR = PROJECT_ROOT / "reports" / "mission_1000"
sys.path.insert(0, str(PKG_DIR))

from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from chat_cli import answer_with_mode


def build_200_cases():
    rng = random.Random(999)
    cases = []
    for i in range(200):
        cat = ("immediate_copy", "delayed_recall", "multi_entity", "correction", "abstention")[i % 5]
        lang = ("en", "hi", "hinglish")[i % 3]
        c1 = f"CV-{rng.randint(10000,99999)}"
        c2 = f"CV-{rng.randint(10000,99999)}"
        if cat == "immediate_copy":
            turns = [f"My code is {c1}."] if lang == "en" else ([f"मेरा कोड {c1} है।"] if lang == "hi" else [f"Mera code {c1} hai."])
            q = "What is my code?" if lang == "en" else ("मेरा कोड क्या है?" if lang == "hi" else "Mera code kya hai?")
            exp = c1
        elif cat == "delayed_recall":
            turns = [f"My code is {c1}.", "Tell me about modular design."]
            q = "What is my code?"
            exp = c1
        elif cat == "multi_entity":
            turns = [f"Project A code is {c1}. Project B code is {c2}."]
            q = "What is Project B code?"
            exp = c2
        elif cat == "correction":
            turns = [f"My code is {c1}.", f"Actually my code is {c2}."]
            q = "What is my code?"
            exp = c2
        else:
            turns = [f"My first code is {c1}."]
            q = "What is my second code?"
            exp = None
        cases.append({"id": f"M1000-B200-{i:03d}", "cat": cat, "lang": lang, "turns": turns, "query": q, "expected": exp})
    return cases


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    cfg = Genesis38MConfig()
    cases = build_200_cases()

    ckpts = {
        "nr072_canonical": PKG_DIR / "chakr_38m_nr072_v020.pt",
        "nr077_3_best": PROJECT_ROOT / "experiments" / "nr077_3" / "checkpoints" / "chakr_38m_nr077_3_best.pt",
        "m1000_exp1_best": PROJECT_ROOT / "experiments" / "mission_1000" / "checkpoints" / "chakr_38m_m1000_exp1_best.pt",
    }

    results = {}
    for name, path in ckpts.items():
        m = ChakrGenesis38M(cfg).to(device)
        st = torch.load(str(path), map_location=device, weights_only=True)
        m.load_state_dict(st["model_state_dict"] if "model_state_dict" in st else st)
        m.eval()
        t0 = time.time()
        passed = 0
        for c in cases:
            mgr = ConversationManager(tok)
            for t in c["turns"]:
                mgr.add_turn("user", t, extract_facts=False)
            mgr.add_turn("user", c["query"], extract_facts=False)
            _, ans = answer_with_mode("neural", mgr, m, tok, c["query"], 0.0, device)
            if c["expected"]:
                ok = c["expected"].lower() in ans.lower()
            else:
                ok = any(k in ans.lower() for k in ("don't know", "not sure", "नहीं पता", "pata nahi", "not provided"))
            if ok:
                passed += 1
        results[name] = {"passed": passed, "total": len(cases), "accuracy_pct": round(100.0 * passed / len(cases), 2), "duration_sec": round(time.time() - t0, 2)}
        print(f"BENCH {name}: {passed}/{len(cases)} ({results[name]['accuracy_pct']}%)")

    (OUT_DIR / "FINAL_BENCHMARK_RESULTS.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
