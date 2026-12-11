"""NR-082: Controlled Training with NR-081 Explicit Copy-Gate & Attention Supervision."""
import hashlib
import json
import math
import random
import statistics
import sys
from collections import Counter
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
DATA_DIR = PROJECT_ROOT / "data" / "sft" / "nr079"
CKPT_DIR = PROJECT_ROOT / "experiments" / "nr082" / "checkpoints"
OUT_DIR = PROJECT_ROOT / "reports" / "nr082"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr079"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr081"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "mission_1000"))

from modeling_chakrgenesis import Genesis38MConfig
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from nr079_model import ChakrCopyAwareModel
from copy_supervision import compute_copy_gate_and_attention_loss
from run_final_benchmark import build_200_cases


def encode(recs, tok, max_len=256, eos_id=1, pad_id=2):
    items = []
    for r in recs:
        p = [0] + tok.encode(r["serialized_prompt"])
        t = tok.encode(" " + r["target_response"]) + [eos_id]
        seq = (p + t)[:max_len]
        lbl = ([-100] * len(p) + t)[:max_len]
        src = p[:max_len]
        pad_seq = max_len - len(seq)
        pad_src = max_len - len(src)
        is_abs = r.get("category") == "abstention"
        items.append((
            seq + [pad_id] * pad_seq,
            lbl + [-100] * pad_seq,
            src + [pad_id] * pad_src,
            [1 if (x != 0 and x != pad_id) else 0 for x in src] + [0] * pad_src,
            is_abs,
        ))
    return items


def eval_loss(model, items, device):
    model.eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(items), 2):
            b = items[i:i + 2]
            x = torch.tensor([z[0] for z in b], dtype=torch.long, device=device)
            y = torch.tensor([z[1] for z in b], dtype=torch.long, device=device)
            s = torch.tensor([z[2] for z in b], dtype=torch.long, device=device)
            m = torch.tensor([z[3] for z in b], dtype=torch.bool, device=device)
            ab = torch.tensor([z[4] for z in b], dtype=torch.bool, device=device)
            pf, pg, ca = model(x, s, m)
            loss, _ = compute_copy_gate_and_attention_loss(pf, pg, ca, y, s, m, is_abstention=ab)
            tot += float(loss.item()) * len(b)
            cnt += len(b)
    return round(tot / max(1, cnt), 4)


def main():
    torch.manual_seed(42)
    random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    cfg = Genesis38MConfig()
    model = ChakrCopyAwareModel(cfg).to(device)
    nr079_ckpt = PROJECT_ROOT / "experiments" / "nr079" / "checkpoints" / "chakr_38m_nr079_best.pt"
    model.load_state_dict(torch.load(str(nr079_ckpt), map_location=device, weights_only=True)["model_state_dict"])

    tr_recs = [json.loads(l) for l in (DATA_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    va_recs = [json.loads(l) for l in (DATA_DIR / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tr_items = encode(tr_recs, tok)
    va_items = encode(va_recs, tok)

    lr, micro_bs, grad_accum, max_epochs = 2e-5, 2, 8, 6
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = (len(tr_items) // (micro_bs * grad_accum)) * max_epochs
    warmup_steps = max(1, int(0.1 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: float(s + 1) / float(warmup_steps) if s < warmup_steps else max(0.1, 0.5 * (1.0 + math.cos(math.pi * float(s - warmup_steps) / float(max(1, total_steps - warmup_steps))))))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best_val, bad, updates = float("inf"), 0, 0
    best_ckpt = CKPT_DIR / "chakr_38m_nr082_best.pt"
    log_lines = []
    for ep in range(1, max_epochs + 1):
        model.train()
        random.shuffle(tr_items)
        opt.zero_grad(set_to_none=True)
        ep_loss, ep_steps = 0.0, 0
        for idx in range(0, len(tr_items), micro_bs):
            b = tr_items[idx:idx + micro_bs]
            x = torch.tensor([z[0] for z in b], dtype=torch.long, device=device)
            y = torch.tensor([z[1] for z in b], dtype=torch.long, device=device)
            s = torch.tensor([z[2] for z in b], dtype=torch.long, device=device)
            m = torch.tensor([z[3] for z in b], dtype=torch.bool, device=device)
            ab = torch.tensor([z[4] for z in b], dtype=torch.bool, device=device)
            pf, pg, ca = model(x, s, m)
            loss, _ = compute_copy_gate_and_attention_loss(pf, pg, ca, y, s, m, is_abstention=ab)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep {ep} idx {idx}")
            (loss / grad_accum).backward()
            ep_loss += float(loss.item())
            ep_steps += 1
            if ep_steps % grad_accum == 0 or (idx + micro_bs) >= len(tr_items):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                updates += 1
        vl = eval_loss(model, va_items, device)
        tl = round(ep_loss / ep_steps, 4)
        log_lines.append(json.dumps({"epoch": ep, "train_loss": tl, "val_loss": vl, "updates": updates}))
        print(f"NR082 Ep {ep}: train_loss={tl} val_loss={vl} updates={updates}")
        if vl < best_val:
            best_val, bad = vl, 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "val_loss": vl}, str(best_ckpt))
        else:
            bad += 1
            if bad >= 2:
                break

    (OUT_DIR / "NR082_TRAINING_LOG.jsonl").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if device == "cuda" else 0.0
    model.load_state_dict(torch.load(str(best_ckpt), map_location=device, weights_only=True)["model_state_dict"])
    model.eval()

    cases = build_200_cases()
    cat_pass = Counter()
    p_gen_rec, p_gen_abs = [], []
    passed = 0
    for c in cases:
        mgr = ConversationManager(tok)
        for t in c["turns"]:
            mgr.add_turn("user", t, extract_facts=False)
        mgr.add_turn("user", c["query"], extract_facts=False)
        pids = mgr.build_prompt_ids(include_summary=False)
        x = torch.tensor([pids], dtype=torch.long, device=device)
        m = (x != 0) & (x != 2)
        with torch.no_grad():
            _, pg, _ = model(x, x, m)
        (p_gen_rec if c["expected"] else p_gen_abs).append(float(pg[0, -1, 0]))
        ans = tok.decode(model.generate_greedy(pids, max_new_tokens=24, device=device)).strip()
        ok = (c["expected"].lower() in ans.lower()) if c["expected"] else any(k in ans.lower() for k in ("don't know", "not sure", "नहीं पता", "pata nahi", "not provided", "missing", "wasn't"))
        if ok:
            passed += 1
            cat_pass[c["cat"]] += 1

    res = {
        "nr082_best": {
            "passed": passed, "total": len(cases),
            "accuracy_pct": round(100.0 * passed / len(cases), 2),
            "by_category": dict(cat_pass),
            "mean_p_gen_recall": round(statistics.mean(p_gen_rec), 4),
            "mean_p_gen_abstention": round(statistics.mean(p_gen_abs), 4),
            "best_val_loss": best_val, "updates": updates, "peak_vram_mb": peak_vram,
            "best_ckpt_sha256": hashlib.sha256(best_ckpt.read_bytes()).hexdigest(),
        }
    }
    (OUT_DIR / "NR082_BENCHMARK_RESULTS.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"NR082_DONE: best_val={best_val} bench={passed}/200 ({res['nr082_best']['accuracy_pct']}%) cats={dict(cat_pass)} p_gen_rec={res['nr082_best']['mean_p_gen_recall']} p_gen_abs={res['nr082_best']['mean_p_gen_abstention']}")


if __name__ == "__main__":
    main()
