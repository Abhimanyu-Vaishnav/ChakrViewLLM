"""NR-101 Experiment D: Controlled Inference-Only Ablations."""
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


def run_ablations(model, tok, device: str):
    ident = "WD-1241"
    mgr = ConversationManager(tok)
    mgr.add_turn("user", f"My vault is {ident}.", extract_facts=False)
    mgr.add_turn("assistant", "Noted.", extract_facts=False)
    mgr.add_turn("user", "What is caching?", extract_facts=False)
    mgr.add_turn("assistant", "Fast memory storage.", extract_facts=False)
    mgr.add_turn("user", "What is my vault?", extract_facts=False)
    pids = mgr.build_prompt_ids(include_summary=False)

    # 1. Full unmasked
    full = trace_generation(model, tok, pids, ident, device)

    # 2. Mask all source tokens except the identifier tokens
    exp_ids = set(tok.encode(ident))
    mask = torch.tensor([[tid in exp_ids for tid in pids]], dtype=torch.bool)
    masked = trace_generation(model, tok, pids, ident, device, src_mask_override=mask)

    return {
        "full_unmasked": {"exact_match": full["exact_match"], "ptr_hit": full["first_tok_ptr_hit"], "first_p_gen": full["first_step_p_gen"], "raw": full["raw_response"]},
        "identifier_only_src_mask": {"exact_match": masked["exact_match"], "ptr_hit": masked["first_tok_ptr_hit"], "first_p_gen": masked["first_step_p_gen"], "raw": masked["raw_response"]},
    }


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
        out[name] = run_ablations(m, tok, device)
        del m
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    out_dir = ROOT / "reports" / "nr101"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "NR101_ABLATION_RESULTS.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
