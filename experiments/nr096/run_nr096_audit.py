"""NR-096: Pointer Attention Root-Cause Investigation (Inference-Only)."""
import hashlib
import json
import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DIR = PROJECT_ROOT / "reports" / "nr096"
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
    ckpt = PROJECT_ROOT / "checkpoints" / "nr092" / "chakr_38m_nr092_ep3.pt"
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == "7aae1ca75e8f0e445d5ab309ec77efe14ca3b2e8f9ee1d7eb5fbefeb814aa763"

    m = ChakrCopyAwareModel(cfg).to(device)
    m.load_state_dict(torch.load(str(ckpt), map_location=device, weights_only=True)["model_state_dict"])
    m.eval()

    probes = [
        ("seen_prefix", "My code is CV-4821.", "What is my code?", "CV-4821"),
        ("unseen_prefix", "My badge is NX-4821.", "What is my badge?", "NX-4821"),
        ("repeated_id", "My code is NX-4821. Confirming NX-4821.", "What is my code?", "NX-4821"),
    ]
    res = []
    for name, ctx, q, exp in probes:
        mgr = ConversationManager(tok)
        mgr.add_turn("user", ctx, extract_facts=False)
        mgr.add_turn("user", q, extract_facts=False)
        pids = mgr.build_prompt_ids(include_summary=False)
        exp_first = tok.encode(" " + exp)[0]
        exp_positions = [i for i, tid in enumerate(pids) if tid == exp_first]

        x = torch.tensor([pids], dtype=torch.long, device=device)
        mask = (x != 0) & (x != 2)
        with torch.no_grad():
            _, pg, ca = m(x, x, mask)
        attn = ca[0, -1]
        tp, ti = torch.topk(attn, 5)
        exp_prob = round(sum(float(attn[pos]) for pos in exp_positions), 4)
        top_pos = int(ti[0])
        res.append({
            "probe": name, "exp_first_id": exp_first, "exp_positions": exp_positions,
            "exp_attn_prob": exp_prob, "top5_positions": ti.tolist(),
            "top_pos_token": tok.decode([pids[top_pos]]), "p_gen": round(float(pg[0, -1, 0]), 4),
        })
    print("NR096_PROBES:", json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
