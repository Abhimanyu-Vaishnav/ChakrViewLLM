"""NR-101 Experiments B & C: Position Sensitivity and Phrasing Sensitivity."""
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


def run_position_and_phrasing(model, tok, device: str):
    ident = "WD-1241"
    # Position variants
    pos_cases = {
        "beginning": [("user", f"My vault is {ident}."), ("assistant", "Ok."), ("user", "Hi."), ("assistant", "Hello."), ("user", "What is my vault?")],
        "middle": [("user", "Hi."), ("assistant", "Hello."), ("user", f"My vault is {ident}."), ("assistant", "Ok."), ("user", "What is my vault?")],
        "end": [("user", "Hi."), ("assistant", "Hello."), ("user", f"My vault is {ident}. What is my vault?")],
        "competing": [("user", f"My badge is CR-9999. My vault is {ident}."), ("user", "What is my vault?")],
    }
    pos_res = {}
    for k, turns in pos_cases.items():
        mgr = ConversationManager(tok)
        for r, t in turns:
            mgr.add_turn(r, t, extract_facts=False)
        tr = trace_generation(model, tok, mgr.build_prompt_ids(include_summary=False), ident, device)
        pos_res[k] = {"exact_match": tr["exact_match"], "ptr_hit": tr["first_tok_ptr_hit"], "first_p_gen": tr["first_step_p_gen"], "raw": tr["raw_response"]}

    # Phrasing variants
    phr_cases = {
        "direct": [("user", f"My vault is {ident}."), ("user", "What is my vault?")],
        "casual": [("user", f"Hey, my vault code happens to be {ident}."), ("user", "Remind me of my vault code?")],
        "indirect": [("user", f"Vault assignment: {ident}."), ("user", "Which code was assigned to the vault?")],
        "corrected": [("user", "My vault is CR-0001."), ("assistant", "Ok."), ("user", f"Actually update it to {ident}."), ("user", "What is my current vault?")],
    }
    phr_res = {}
    for k, turns in phr_cases.items():
        mgr = ConversationManager(tok)
        for r, t in turns:
            mgr.add_turn(r, t, extract_facts=False)
        tr = trace_generation(model, tok, mgr.build_prompt_ids(include_summary=False), ident, device)
        phr_res[k] = {"exact_match": tr["exact_match"], "ptr_hit": tr["first_tok_ptr_hit"], "first_p_gen": tr["first_step_p_gen"], "raw": tr["raw_response"]}

    return {"position": pos_res, "phrasing": phr_res}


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
        out[name] = run_position_and_phrasing(m, tok, device)
        del m
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    out_dir = ROOT / "reports" / "nr101"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "NR101_POSITION_PHRASING_RESULTS.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
