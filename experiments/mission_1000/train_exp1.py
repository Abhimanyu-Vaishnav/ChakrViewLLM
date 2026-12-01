"""Mission 1000 (WS5): Experiment 1 — ConversationManager-Aligned High-Density SFT."""
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
DATA_DIR = PROJECT_ROOT / "data" / "sft" / "mission_1000"
CKPT_DIR = PROJECT_ROOT / "experiments" / "mission_1000" / "checkpoints"
OUT_DIR = PROJECT_ROOT / "reports" / "mission_1000"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))

from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from chat_cli import answer_with_mode


def encode_aligned(recs, tok, max_len=512, eos_id=1, pad_id=2):
    items = []
    for r in recs:
        p_ids = [0] + tok.encode(r["serialized_prompt"])
        r_ids = tok.encode(" " + r["target_response"]) + [eos_id]
        seq = (p_ids + r_ids)[:max_len]
        lbl = ([-100] * len(p_ids) + r_ids)[:max_len]
        if not any(x != -100 for x in lbl):
            continue
        pad_n = max_len - len(seq)
        items.append((seq + [pad_id] * pad_n, lbl + [-100] * pad_n))
    return items


def eval_loss(model, items, device, batch_size=2):
    model.eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(items), batch_size):
            b = items[i:i + batch_size]
            x = torch.tensor([z[0] for z in b], dtype=torch.long, device=device)
            y = torch.tensor([z[1] for z in b], dtype=torch.long, device=device)
            out = model(x)
            logits = out[0] if isinstance(out, tuple) else out
            loss = F.cross_entropy(logits[:, :-1, :].contiguous().view(-1, logits.size(-1)), y[:, 1:].contiguous().view(-1), ignore_index=-100)
            tot += float(loss.item()) * len(b)
            cnt += len(b)
    return round(tot / max(1, cnt), 4)


def eval_neural_probes(model, tok, device):
    probes = [
        ("exact_copy_en", ["My code is PRJ-KAVACH-731."], "What is my code?", "PRJ-KAVACH-731"),
        ("one_turn_hi", ["मेरा नाम अमित_529 है।"], "मेरा नाम क्या है?", "अमित_529"),
        ("one_turn_hg", ["Mera shehar Jaipur_308 hai."], "Mera shehar kya hai?", "Jaipur_308"),
        ("correction_en", ["My name is Alice_11.", "Actually my name is Bob_22."], "What is my name?", "Bob_22"),
        ("multi_entity", ["Project A code is PRJ-A-101.", "Project B code is PRJ-B-202."], "What is Project B code?", "PRJ-B-202"),
        ("ambiguous", ["Project A code is PRJ-A-101.", "Project B code is PRJ-B-202."], "What is my project code?", None),
        ("unrelated", ["My name is Alice_11."], "What is the capital of France?", None),
    ]
    res, passed = [], 0
    for name, turns, q, exp in probes:
        mgr = ConversationManager(tok)
        for t in turns:
            mgr.add_turn("user", t, extract_facts=False)
        mgr.add_turn("user", q, extract_facts=False)
        lbl, ans = answer_with_mode("neural", mgr, model, tok, q, 0.0, device)
        ok = (exp is not None and exp.lower() in ans.lower()) if exp else ("don't know" in ans.lower() or "not sure" in ans.lower() or "pata nahi" in ans.lower() or "नहीं पता" in ans.lower())
        if ok:
            passed += 1
        res.append({"probe": name, "query": q, "expected": exp, "response": ans, "passed": ok})
    return {"passed": passed, "total": len(probes), "probes": res}


def main():
    torch.manual_seed(42)
    random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    cfg = Genesis38MConfig()
    model = ChakrGenesis38M(cfg).to(device)
    ckpt = torch.load(str(PKG_DIR / "chakr_38m_nr072_v020.pt"), map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)

    tr_recs = [json.loads(l) for l in (DATA_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    va_recs = [json.loads(l) for l in (DATA_DIR / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    te_recs = [json.loads(l) for l in (DATA_DIR / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    tr_items = encode_aligned(tr_recs, tok)
    va_items = encode_aligned(va_recs, tok)
    te_items = encode_aligned(te_recs, tok)

    lr, micro_bs, grad_accum, max_epochs = 5e-5, 2, 8, 6
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = (len(tr_items) // (micro_bs * grad_accum)) * max_epochs
    warmup_steps = max(1, int(0.1 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: float(s + 1) / float(warmup_steps) if s < warmup_steps else max(0.1, 0.5 * (1.0 + math.cos(math.pi * float(s - warmup_steps) / float(max(1, total_steps - warmup_steps))))))

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best_val = float("inf")
    best_ckpt = CKPT_DIR / "chakr_38m_m1000_exp1_best.pt"
    opt_updates = 0
    for ep in range(1, max_epochs + 1):
        model.train()
        random.shuffle(tr_items)
        opt.zero_grad(set_to_none=True)
        ep_loss, ep_steps = 0.0, 0
        for idx in range(0, len(tr_items), micro_bs):
            b = tr_items[idx:idx + micro_bs]
            x = torch.tensor([z[0] for z in b], dtype=torch.long, device=device)
            y = torch.tensor([z[1] for z in b], dtype=torch.long, device=device)
            out = model(x)
            logits = out[0] if isinstance(out, tuple) else out
            loss = F.cross_entropy(logits[:, :-1, :].contiguous().view(-1, logits.size(-1)), y[:, 1:].contiguous().view(-1), ignore_index=-100)
            (loss / grad_accum).backward()
            ep_loss += float(loss.item())
            ep_steps += 1
            if ep_steps % grad_accum == 0 or (idx + micro_bs) >= len(tr_items):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_updates += 1
        vl = eval_loss(model, va_items, device)
        print(f"Exp1 Ep {ep}: train_loss={round(ep_loss/ep_steps,4)} val_loss={vl} updates={opt_updates}")
        if vl < best_val:
            best_val = vl
            torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "val_loss": vl}, str(best_ckpt))

    best_state = torch.load(str(best_ckpt), map_location=device, weights_only=True)
    model.load_state_dict(best_state["model_state_dict"])
    probes_after = eval_neural_probes(model, tok, device)
    te_loss = eval_loss(model, te_items, device)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if device == "cuda" else 0.0
    sha = hashlib.sha256(best_ckpt.read_bytes()).hexdigest()

    summary = {
        "experiment": "exp1_aligned_high_density",
        "best_val_loss": best_val,
        "test_loss": te_loss,
        "opt_updates": opt_updates,
        "peak_vram_mb": peak_vram,
        "best_ckpt_sha256": sha,
        "neural_probes": probes_after,
    }
    (OUT_DIR / "EXP1_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"EXP1_DONE: best_val={best_val} test_loss={te_loss} probes={probes_after['passed']}/{probes_after['total']} vram={peak_vram}MB")


if __name__ == "__main__":
    main()
