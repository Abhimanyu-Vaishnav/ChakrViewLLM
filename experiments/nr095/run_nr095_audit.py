"""NR-095: Copy-Gate Calibration & Pointer Pathway Audit (Inference-Only)."""
import hashlib
import json
import statistics
import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DIR = PROJECT_ROOT / "reports" / "nr095"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr079"))

from modeling_chakrgenesis import Genesis38MConfig
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from nr079_model import ChakrCopyAwareModel


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    cfg = Genesis38MConfig()

    target_cats = {"multiturn_memory", "followup", "exact_copy", "correction", "instruction"}
    cases = [c for c in (json.loads(l) for l in (PROJECT_ROOT / "data" / "sft" / "nr093" / "challenge_200.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()) if c["category"] in target_cats]

    ckpts = {
        "nr089_best": PROJECT_ROOT / "checkpoints" / "nr089" / "chakr_38m_nr089_best.pt",
        "nr092_ep3": PROJECT_ROOT / "checkpoints" / "nr092" / "chakr_38m_nr092_ep3.pt",
    }
    assert hashlib.sha256(ckpts["nr092_ep3"].read_bytes()).hexdigest() == "7aae1ca75e8f0e445d5ab309ec77efe14ca3b2e8f9ee1d7eb5fbefeb814aa763"

    stats = {}
    for name, path in ckpts.items():
        m = ChakrCopyAwareModel(cfg).to(device)
        m.load_state_dict(torch.load(str(path), map_location=device, weights_only=True)["model_state_dict"])
        m.eval()
        pg_vals, attn_hit = [], 0
        for c in cases:
            mgr = ConversationManager(tok)
            for role, txt in c["turns"]:
                mgr.add_turn(role, txt, extract_facts=False)
            pids = mgr.build_prompt_ids(include_summary=False)
            x = torch.tensor([pids], dtype=torch.long, device=device)
            mask = (x != 0) & (x != 2)
            with torch.no_grad():
                _, pg, ca = m(x, x, mask)
            pg_vals.append(float(pg[0, -1, 0]))
            top_pos = int(ca[0, -1].argmax())
            exp_first = tok.encode(" " + c["expected"])[0]
            if pids[top_pos] == exp_first:
                attn_hit += 1
        stats[name] = {
            "mean_p_gen": round(statistics.mean(pg_vals), 4),
            "median_p_gen": round(statistics.median(pg_vals), 4),
            "pointer_first_tok_hit": attn_hit,
            "total": len(cases),
        }
    print("NR095_STATS:", stats)


if __name__ == "__main__":
    main()
