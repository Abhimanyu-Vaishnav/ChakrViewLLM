"""NR-101 Experiment A: Distractor-Turn Sensitivity."""
import gc
import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "nr079"))
sys.path.insert(0, str(ROOT / "experiments" / "nr101"))

from conversation_manager import ConversationManager
from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel
from tokenization_chakrview import load_tokenizer_artifacts
from pointer_diagnostics import trace_generation

DISTRACTORS = [
    ("user", "What is caching?", "assistant", "Fast memory storage."),
    ("user", "Explain DNS briefly.", "assistant", "DNS maps domain names to IP addresses."),
    ("user", "What is HTTP 200?", "assistant", "It means OK."),
    ("user", "What is a hash?", "assistant", "A fixed-size digest of data."),
]


def run_distractor_suite(model, tok, device: str):
    items = [("WD-1241", "vault"), ("CR-4821", "badge"), ("HZ-9034", "permit"), ("PL-3318", "safe")]
    conditions = ["0_distractors", "1_distractor", "2_distractors", "4_distractors"]
    summary = {c: {"exact": 0, "ptr_hit": 0, "p_gens": [], "total": len(items)} for c in conditions}

    for ident, noun in items:
        for cond in conditions:
            n_dist = int(cond.split("_")[0])
            mgr = ConversationManager(tok)
            mgr.add_turn("user", f"My {noun} is {ident}.", extract_facts=False)
            mgr.add_turn("assistant", "Noted.", extract_facts=False)
            for u, _, a, _ in DISTRACTORS[:n_dist]:
                mgr.add_turn("user", u, extract_facts=False)
                mgr.add_turn("assistant", a, extract_facts=False)
            mgr.add_turn("user", f"What is my {noun}?", extract_facts=False)
            pids = mgr.build_prompt_ids(include_summary=False)
            tr = trace_generation(model, tok, pids, ident, device)
            if tr["exact_match"]:
                summary[cond]["exact"] += 1
            if tr["first_tok_ptr_hit"]:
                summary[cond]["ptr_hit"] += 1
            if tr["first_step_p_gen"] is not None:
                summary[cond]["p_gens"].append(tr["first_step_p_gen"])

    for cond in conditions:
        pg = summary[cond].pop("p_gens")
        summary[cond]["mean_first_p_gen"] = round(sum(pg) / len(pg), 4) if pg else None
    return summary


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    cfg = Genesis38MConfig()
    ckpts = {
        "nr092_ep3": ROOT / "checkpoints" / "nr092" / "chakr_38m_nr092_ep3.pt",
        "nr097_best": ROOT / "checkpoints" / "nr097" / "chakr_38m_nr097_best.pt",
    }
    out = {}
    for name, path in ckpts.items():
        m = ChakrCopyAwareModel(cfg).to(device)
        m.load_state_dict(torch.load(str(path), map_location=device, weights_only=True)["model_state_dict"])
        m.eval()
        out[name] = run_distractor_suite(m, tok, device)
        del m
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    out_dir = ROOT / "reports" / "nr101"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "NR101_DISTRACTOR_RESULTS.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
