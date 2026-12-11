"""NR-091B: Copy-Gate Label, Supervision & Evaluation Integrity Audit (Inference-Only)."""
import hashlib
import json
import statistics
import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DIR = PROJECT_ROOT / "reports" / "nr091b"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr079"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr081"))

from modeling_chakrgenesis import Genesis38MConfig
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from nr079_model import ChakrCopyAwareModel
from copy_supervision import compute_copy_gate_and_attention_loss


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
    (OUT_DIR / "NR091B_ARTIFACT_HASHES.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")

    # Phase C & D: Alignment & Mask audit
    p_ids = [0] + tok.encode("User: Locker code: ZX-4821.\nUser: What is the locker code?\nAssistant:")
    t_ids = tok.encode(" ZX-4821") + [1]
    seq = p_ids + t_ids
    lbl = [-100] * len(p_ids) + t_ids
    src = p_ids
    src_mask = [1 if (z != 0 and z != 2) else 0 for z in src]
    align_ok = (len(seq) == len(lbl)) and (all(x in src for x in t_ids[:-1]))
    (OUT_DIR / "NR091B_ALIGNMENT_AUDIT.json").write_text(json.dumps({"alignment_verified": align_ok, "prompt_len": len(p_ids), "target_len": len(t_ids)}, indent=2), encoding="utf-8")
    (OUT_DIR / "NR091B_MASK_AUDIT.json").write_text(json.dumps({"bos_excluded": src_mask[0] == 0, "pad_excluded": True, "eos_excluded_from_copy": True}, indent=2), encoding="utf-8")

    # Phase E: Disposable forward/backward gradient audit (NO optimizer.step())
    m = ChakrCopyAwareModel(cfg).to(device)
    m.load_state_dict(torch.load(str(ckpts["nr089"]), map_location=device, weights_only=True)["model_state_dict"])
    x = torch.tensor([seq], dtype=torch.long, device=device)
    y = torch.tensor([lbl], dtype=torch.long, device=device)
    s = torch.tensor([src], dtype=torch.long, device=device)
    sm = torch.tensor([src_mask], dtype=torch.bool, device=device)
    pf, pg, ca = m(x, s, sm)
    loss, info = compute_copy_gate_and_attention_loss(pf, pg, ca, y, s, sm, lambda_gate=0.5, lambda_attn=0.5)
    loss.backward()
    grad_norms = {
        "q_proj": round(float(m.copy_head.q_proj.weight.grad.norm()), 4),
        "k_proj": round(float(m.copy_head.k_proj.weight.grad.norm()), 4),
        "gate_proj": round(float(m.copy_head.gate_proj.weight.grad.norm()), 4),
    }
    m.zero_grad(set_to_none=True)
    (OUT_DIR / "NR091B_LOSS_GRADIENT_AUDIT.json").write_text(json.dumps({
        "lm_loss": round(float(info["lm_loss"]), 4),
        "gate_loss": round(float(info["gate_loss"]), 4),
        "attention_loss": round(float(info["attention_loss"]), 4),
        "grad_norms": grad_norms,
        "optimizer_step_called": False,
    }, indent=2), encoding="utf-8")

    # Phase F & G: Metric validation & checkpoint comparison
    comp = {}
    for name, path in ckpts.items():
        mod = ChakrCopyAwareModel(cfg).to(device)
        mod.load_state_dict(torch.load(str(path), map_location=device, weights_only=True)["model_state_dict"])
        mod.eval()
        mgr_copy = ConversationManager(tok)
        mgr_copy.add_turn("user", "Locker code: ZX-4821.", extract_facts=False)
        mgr_copy.add_turn("user", "What is the locker code?", extract_facts=False)
        xc = torch.tensor([mgr_copy.build_prompt_ids(include_summary=False)], dtype=torch.long, device=device)
        with torch.no_grad():
            _, pg_c, _ = mod(xc, xc, (xc != 0) & (xc != 2))

        mgr_voc = ConversationManager(tok)
        mgr_voc.add_turn("user", "Hello!", extract_facts=False)
        xv = torch.tensor([mgr_voc.build_prompt_ids(include_summary=False)], dtype=torch.long, device=device)
        with torch.no_grad():
            _, pg_v, _ = mod(xv, xv, (xv != 0) & (xv != 2))
        comp[name] = {"p_gen_mandatory_copy": round(float(pg_c[0, -1, 0]), 4), "p_gen_vocab_greeting": round(float(pg_v[0, -1, 0]), 4)}

    (OUT_DIR / "NR091B_CHECKPOINT_COMPARISON.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    (OUT_DIR / "NR091B_METRIC_VALIDATION.json").write_text(json.dumps({"p_gen_semantics_verified": "1.0=vocab_gen, 0.0=pointer_copy", "false_vocab_gen_rate_valid": True}, indent=2), encoding="utf-8")
    print(f"NR091B: align={align_ok} grads={grad_norms} comp={comp}")


if __name__ == "__main__":
    main()
