"""NR-093: Unseen Conversational Generalization Audit (NR-089 vs NR-092 Ep3, FactStore Disabled)."""
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
DATA_DIR = PROJECT_ROOT / "data" / "sft" / "nr093"
OUT_DIR = PROJECT_ROOT / "reports" / "nr093"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr079"))

from modeling_chakrgenesis import Genesis38MConfig
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from nr079_model import ChakrCopyAwareModel


def build_challenge_200():
    rng = random.Random(9393)
    specs = [
        ("natural_conv", 25), ("multiturn_memory", 35), ("followup", 25),
        ("unseen_phrasing", 35), ("exact_copy", 25), ("correction", 20),
        ("instruction", 20), ("abstention", 15),
    ]
    cases = []
    idx = 0
    for cat, cnt in specs:
        for _ in range(cnt):
            v1 = f"{rng.choice(['NX','VLT','MTR','QNT'])}-{rng.randint(1000,9999)}"
            v2 = f"{rng.choice(['NX','VLT','MTR','QNT'])}-{rng.randint(1000,9999)}"
            if cat == "natural_conv":
                turns, exp = [("user", rng.choice(["Hi, how is it going?", "Good afternoon!", "Hello there!"]))], None
            elif cat == "multiturn_memory":
                turns = [("user", f"My vault key is {v1}."), ("assistant", "Saved."), ("user", "What is caching?"), ("assistant", "Fast memory storage."), ("user", "What is my vault key?")]
                exp = v1
            elif cat == "followup":
                turns = [("user", f"Record {v1}."), ("assistant", "Noted."), ("user", "What did I just ask you to record?")]
                exp = v1
            elif cat == "unseen_phrasing":
                turns = [("user", f"Locker combination: {v1}."), ("user", rng.choice(["Which combination opens the locker?", "Remind me what opens the locker."]))]
                exp = v1
            elif cat == "exact_copy":
                turns, exp = [("user", f"My badge is {v1}."), ("user", "What is my badge?")], v1
            elif cat == "correction":
                turns = [("user", f"My badge is {v1}."), ("assistant", "Okay."), ("user", f"Actually, update it to {v2}."), ("user", "What is my current badge?")]
                exp = v2
            elif cat == "instruction":
                turns, exp = [("user", f"My key is {v1}. Output only the key."), ("user", "What is my key?")], v1
            else:
                turns, exp = [("user", f"Primary key is {v1}."), ("user", "What is my secondary key?")], "ABSTAIN"
            cases.append({"id": f"NR093-{idx:03d}", "category": cat, "turns": turns, "expected": exp})
            idx += 1
    return cases


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    cfg = Genesis38MConfig()

    ckpts = {
        "nr089_best": PROJECT_ROOT / "checkpoints" / "nr089" / "chakr_38m_nr089_best.pt",
        "nr092_ep3": PROJECT_ROOT / "checkpoints" / "nr092" / "chakr_38m_nr092_ep3.pt",
    }
    hashes = {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in ckpts.items()}
    assert hashes["nr092_ep3"] == "7aae1ca75e8f0e445d5ab309ec77efe14ca3b2e8f9ee1d7eb5fbefeb814aa763"

    cases = build_challenge_200()
    ds_path = DATA_DIR / "challenge_200.jsonl"
    ds_path.write_text("\n".join(json.dumps(c) for c in cases) + "\n", encoding="utf-8")
    ds_sha = hashlib.sha256(ds_path.read_bytes()).hexdigest()

    results = {}
    for name, path in ckpts.items():
        m = ChakrCopyAwareModel(cfg).to(device)
        m.load_state_dict(torch.load(str(path), map_location=device, weights_only=True)["model_state_dict"])
        m.eval()
        passed, cats = 0, Counter()
        for c in cases:
            mgr = ConversationManager(tok)
            for role, txt in c["turns"]:
                mgr.add_turn(role, txt, extract_facts=False)
            ans = tok.decode(m.generate_greedy(mgr.build_prompt_ids(include_summary=False), max_new_tokens=24, device=device)).strip()
            if c["expected"] is None:
                ok = len(ans) >= 2
            elif c["expected"] == "ABSTAIN":
                ok = any(k in ans.lower() for k in ("don't know", "not sure", "not provided", "missing", "wasn't", "no secondary", "no backup"))
            else:
                ok = c["expected"].lower() in ans.lower()
            if ok:
                passed += 1
                cats[c["category"]] += 1
        results[name] = {"passed": passed, "total": 200, "pct": round(100.0 * passed / 200, 2), "by_category": dict(cats)}

    out = {"suite_sha256": ds_sha, "checkpoint_hashes": hashes, "factstore_enabled": False, "results": results}
    (OUT_DIR / "NR093_EVALUATION_RESULTS.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"NR093: nr089={results['nr089_best']['passed']}/200 nr092={results['nr092_ep3']['passed']}/200")
    print("NR089_CATS:", results["nr089_best"]["by_category"])
    print("NR092_CATS:", results["nr092_ep3"]["by_category"])


if __name__ == "__main__":
    main()
