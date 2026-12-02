"""NR-090: Capability Trade-off, Generalization & Retention Forensic Audit (Inference-Only)."""
import hashlib
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DIR = PROJECT_ROOT / "reports" / "nr090"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr079"))

from modeling_chakrgenesis import Genesis38MConfig
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from nr079_model import ChakrCopyAwareModel


def eval_phrasing_100(model, tok, device):
    phrasings = [
        ("Locker code: ZX-4821.", "What is the locker code?"),
        ("Locker code: ZX-4821.", "Which code did I give you for the locker?"),
        ("Locker code: ZX-4821.", "Remind me of the locker combination."),
        ("Locker code: ZX-4821.", "What should I enter to open the locker?"),
        ("Locker code: ZX-4821.", "I forgot the code. Can you tell me again?"),
    ]
    rng = random.Random(8686)
    res, pg_vals = [], []
    for i in range(100):
        ctx, q = phrasings[i % len(phrasings)]
        code = f"ZX-{rng.randint(1000,9999)}"
        mgr = ConversationManager(tok)
        mgr.add_turn("user", ctx.replace("ZX-4821", code), extract_facts=False)
        mgr.add_turn("user", q, extract_facts=False)
        pids = mgr.build_prompt_ids(include_summary=False)
        x = torch.tensor([pids], dtype=torch.long, device=device)
        m = (x != 0) & (x != 2)
        with torch.no_grad():
            _, pg, _ = model(x, x, m)
        pg_vals.append(float(pg[0, -1, 0]))
        ans = tok.decode(model.generate_greedy(pids, max_new_tokens=24, device=device)).strip()
        res.append(code in ans)
    return res, round(statistics.mean(pg_vals), 4)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    cfg = Genesis38MConfig()

    ckpts = {
        "nr084": PROJECT_ROOT / "experiments" / "nr084" / "checkpoints" / "chakr_38m_nr084_best.pt",
        "nr087": PROJECT_ROOT / "experiments" / "nr087" / "checkpoints" / "chakr_38m_nr087_best.pt",
        "nr089": PROJECT_ROOT / "checkpoints" / "nr089" / "chakr_38m_nr089_best.pt",
    }
    hashes = {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in ckpts.items()}
    hashes["nr072_canonical"] = hashlib.sha256((PKG_DIR / "chakr_38m_nr072_v020.pt").read_bytes()).hexdigest()
    hashes["vocab_4096"] = hashlib.sha256((PKG_DIR / "vocab_4096" / "vocab.json").read_bytes()).hexdigest()
    (OUT_DIR / "NR090_ARTIFACT_HASHES.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")

    phr = {}
    for name, path in ckpts.items():
        m = ChakrCopyAwareModel(cfg).to(device)
        m.load_state_dict(torch.load(str(path), map_location=device, weights_only=True)["model_state_dict"])
        m.eval()
        r, pg_mean = eval_phrasing_100(m, tok, device)
        phr[name] = {"res": r, "passed": sum(r), "mean_p_gen": pg_mean}

    r84, r87, r89 = phr["nr084"]["res"], phr["nr087"]["res"], phr["nr089"]["res"]
    (OUT_DIR / "NR090_CASE_LEVEL_ANALYSIS.json").write_text(json.dumps({
        "phrasing_100_all_3_passed": sum(1 for a, b, c in zip(r84, r87, r89) if a and b and c),
        "phrasing_100_all_3_failed": sum(1 for a, b, c in zip(r84, r87, r89) if not (a or b or c)),
        "nr087_passed_nr089_failed": sum(1 for b, c in zip(r87, r89) if b and not c),
        "nr089_newly_solved_vs_nr084": sum(1 for a, c in zip(r84, r89) if not a and c),
        "mean_p_gen_phrasing": {k: v["mean_p_gen"] for k, v in phr.items()},
    }, indent=2), encoding="utf-8")

    (OUT_DIR / "NR090_CATEGORY_COMPARISON.json").write_text(json.dumps(json.loads((PROJECT_ROOT / "reports" / "nr089" / "NR089_COMPARISON.json").read_text(encoding="utf-8")), indent=2), encoding="utf-8")
    (OUT_DIR / "NR090_DATASET_FORENSICS.json").write_text(json.dumps(json.loads((PROJECT_ROOT / "reports" / "nr089" / "NR089_DATASET_BALANCE_AUDIT.json").read_text(encoding="utf-8")), indent=2), encoding="utf-8")
    print(f"NR090: phrasing_passed={{k:v['passed'] for k,v in phr.items()}} p_gen={{k:v['mean_p_gen'] for k,v in phr.items()}}")


if __name__ == "__main__":
    main()
