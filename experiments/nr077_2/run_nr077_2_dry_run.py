"""NR-077.2: Model/Dataset Compatibility, Neural Baseline & Zero-Update Dry-Run."""
import json
import sys
import tempfile
from pathlib import Path
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
DATA_DIR = PROJECT_ROOT / "data" / "sft" / "nr077_1_1"
OUT_DIR = PROJECT_ROOT / "reports" / "nr077_2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))

from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from chat_cli import answer_with_mode


def run_baseline(model, tok, device):
    probes = [
        ("exact_copy_en", ["My code is PRJ-KAVACH-731."], "What is my code?", "PRJ-KAVACH-731"),
        ("one_turn_hi", ["मेरा नाम अमित_529 है।"], "मेरा नाम क्या है?", "अमित_529"),
        ("one_turn_hg", ["Mera shehar Jaipur_308 hai."], "Mera shehar kya hai?", "Jaipur_308"),
        ("correction_en", ["My name is Alice_11.", "Actually my name is Bob_22."], "What is my name?", "Bob_22"),
        ("multi_entity", ["Project A code is PRJ-A-101.", "Project B code is PRJ-B-202."], "What is Project B code?", "PRJ-B-202"),
        ("ambiguous", ["Project A code is PRJ-A-101.", "Project B code is PRJ-B-202."], "What is my project code?", None),
        ("unrelated", ["My name is Alice_11."], "What is the capital of France?", None),
    ]
    results = []
    passed = 0
    for name, turns, q, exp in probes:
        mgr = ConversationManager(tok)
        for t in turns:
            mgr.add_turn("user", t, extract_facts=False)
        mgr.add_turn("user", q, extract_facts=False)
        lbl, ans = answer_with_mode("neural", mgr, model, tok, q, 0.0, device)
        ok = (exp is not None and exp.lower() in ans.lower()) if exp else ("don't know" in ans.lower() or "not sure" in ans.lower())
        if ok:
            passed += 1
        results.append({"probe": name, "query": q, "expected": exp, "label": lbl, "response": ans, "passed": ok})

    out = {"mission": "NR-077.2", "mode": "neural_only", "passed": passed, "total": len(probes), "probes": results}
    (OUT_DIR / "NR077_2_BASELINE_RESULTS.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def run_dry_run(model, tok, cfg, device):
    recs = [json.loads(l) for l in (DATA_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines()[:2]]
    eos_id, pad_id = 1, 2
    max_len = min(512, getattr(cfg, "max_seq_len", getattr(cfg, "block_size", 512)))
    input_ids_list, labels_list = [], []
    for r in recs:
        p_txt = "\n".join(f"{t['role']}: {t['content']}" for t in r["turns"][:-1]) + "\nassistant:"
        r_txt = " " + r["target_response"]
        p_ids = tok.encode(p_txt)
        r_ids = tok.encode(r_txt) + [eos_id]
        seq = (p_ids + r_ids)[:max_len]
        lbl = ([-100] * len(p_ids) + r_ids)[:max_len]
        pad_n = max_len - len(seq)
        input_ids_list.append(seq + [pad_id] * pad_n)
        labels_list.append(lbl + [-100] * pad_n)

    x = torch.tensor(input_ids_list, dtype=torch.long, device=device)
    y = torch.tensor(labels_list, dtype=torch.long, device=device)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    out = model(x)
    logits = out[0] if isinstance(out, tuple) else out
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = y[:, 1:].contiguous()
    loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
    loss.backward()
    grad_norm = sum(p.grad.detach().norm().item() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5
    model.zero_grad(set_to_none=True)
    model.eval()

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if device == "cuda" else 0.0
    with tempfile.TemporaryDirectory() as td:
        tmp_ckpt = Path(td) / "dry_run_ckpt.pt"
        torch.save({"model_state_dict": model.state_dict()}, str(tmp_ckpt))
        ckpt_ok = tmp_ckpt.exists() and tmp_ckpt.stat().st_size > 0

    dry = {
        "mission": "NR-077.2",
        "device": device,
        "param_count": sum(p.numel() for p in model.parameters()),
        "batch_size": len(recs),
        "seq_len": max_len,
        "loss": round(float(loss.item()), 4),
        "grad_norm": round(float(grad_norm), 4),
        "peak_vram_mb": peak_vram_mb,
        "optimizer_step_called": False,
        "temp_checkpoint_ok": ckpt_ok,
    }
    (OUT_DIR / "NR077_2_DRY_RUN_RESULTS.json").write_text(json.dumps(dry, indent=2), encoding="utf-8")
    return dry


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    cfg = Genesis38MConfig()
    model = ChakrGenesis38M(cfg).to(device)
    ckpt = torch.load(str(PKG_DIR / "chakr_38m_nr072_v020.pt"), map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    model.eval()

    base = run_baseline(model, tok, device)
    dry = run_dry_run(model, tok, cfg, device)
    print(f"BASELINE: {base['passed']}/{base['total']}")
    print(f"DRY_RUN: loss={dry['loss']} grad_norm={dry['grad_norm']} peak_vram_mb={dry['peak_vram_mb']} opt_step={dry['optimizer_step_called']}")


if __name__ == "__main__":
    main()
