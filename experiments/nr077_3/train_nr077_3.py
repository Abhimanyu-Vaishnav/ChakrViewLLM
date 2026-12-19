"""NR-077.3: Authorized Controlled Training Execution (Config B, max 3 epochs)."""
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
DATA_DIR = PROJECT_ROOT / "data" / "sft" / "nr077_1_1"
CKPT_DIR = PROJECT_ROOT / "experiments" / "nr077_3" / "checkpoints"
OUT_DIR = PROJECT_ROOT / "reports" / "nr077_3"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))

from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from chat_cli import answer_with_mode


def encode_records(recs, tok, max_len=512, eos_id=1, pad_id=2):
    items = []
    for r in recs:
        p_txt = "\n".join(f"{t['role']}: {t['content']}" for t in r["turns"][:-1]) + "\nassistant:"
        r_txt = " " + r["target_response"]
        p_ids = tok.encode(p_txt)
        r_ids = tok.encode(r_txt) + [eos_id]
        seq = (p_ids + r_ids)[:max_len]
        lbl = ([-100] * len(p_ids) + r_ids)[:max_len]
        if not any(x != -100 for x in lbl):
            continue
        pad_n = max_len - len(seq)
        items.append((seq + [pad_id] * pad_n, lbl + [-100] * pad_n))
    return items


def eval_loss(model, items, device, batch_size=2):
    model.eval()
    total_loss, count = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(items), batch_size):
            batch = items[i:i + batch_size]
            x = torch.tensor([b[0] for b in batch], dtype=torch.long, device=device)
            y = torch.tensor([b[1] for b in batch], dtype=torch.long, device=device)
            out = model(x)
            logits = out[0] if isinstance(out, tuple) else out
            loss = F.cross_entropy(logits[:, :-1, :].contiguous().view(-1, logits.size(-1)), y[:, 1:].contiguous().view(-1), ignore_index=-100)
            total_loss += float(loss.item()) * len(batch)
            count += len(batch)
    return round(total_loss / max(1, count), 4)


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
    results, passed = [], 0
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
    return {"passed": passed, "total": len(probes), "probes": results}


def main():
    torch.manual_seed(42)
    random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    cfg = Genesis38MConfig()
    model = ChakrGenesis38M(cfg).to(device)
    init_ckpt_path = PKG_DIR / "chakr_38m_nr072_v020.pt"
    ckpt = torch.load(str(init_ckpt_path), map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)

    train_recs = [json.loads(l) for l in (DATA_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_recs = [json.loads(l) for l in (DATA_DIR / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_recs = [json.loads(l) for l in (DATA_DIR / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    train_items = encode_records(train_recs, tok)
    val_items = encode_records(val_recs, tok)
    test_items = encode_records(test_recs, tok)

    baseline_probes = eval_neural_probes(model, tok, device)
    baseline_val_loss = eval_loss(model, val_items, device)

    lr, micro_bs, grad_accum, max_epochs = 2e-5, 2, 8, 3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = (len(train_items) // (micro_bs * grad_accum)) * max_epochs
    warmup_steps = max(1, int(0.1 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best_val = float("inf")
    best_ckpt = CKPT_DIR / "chakr_38m_nr077_3_best.pt"
    log_lines = []
    opt_updates = 0
    bad_epochs = 0
    t_start = time.time()

    for epoch in range(1, max_epochs + 1):
        model.train()
        random.shuffle(train_items)
        opt.zero_grad(set_to_none=True)
        ep_loss, ep_steps = 0.0, 0
        for idx in range(0, len(train_items), micro_bs):
            batch = train_items[idx:idx + micro_bs]
            x = torch.tensor([b[0] for b in batch], dtype=torch.long, device=device)
            y = torch.tensor([b[1] for b in batch], dtype=torch.long, device=device)
            out = model(x)
            logits = out[0] if isinstance(out, tuple) else out
            loss = F.cross_entropy(logits[:, :-1, :].contiguous().view(-1, logits.size(-1)), y[:, 1:].contiguous().view(-1), ignore_index=-100)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch} idx {idx}")
            (loss / grad_accum).backward()
            ep_loss += float(loss.item())
            ep_steps += 1
            if ep_steps % grad_accum == 0 or (idx + micro_bs) >= len(train_items):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_updates += 1

        train_loss = round(ep_loss / max(1, ep_steps), 4)
        val_loss = eval_loss(model, val_items, device)
        log_entry = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": round(sched.get_last_lr()[0], 8), "opt_updates": opt_updates}
        log_lines.append(json.dumps(log_entry))
        print(f"Epoch {epoch}: train_loss={train_loss} val_loss={val_loss} opt_updates={opt_updates}")

        if val_loss < best_val:
            best_val = val_loss
            bad_epochs = 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "val_loss": val_loss}, str(best_ckpt))
        else:
            bad_epochs += 1
            if bad_epochs >= 2:
                break

    (OUT_DIR / "NR077_3_TRAINING_LOG.jsonl").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if device == "cuda" else 0.0

    # Load best checkpoint for Phase 5
    best_state = torch.load(str(best_ckpt), map_location=device, weights_only=True)
    model.load_state_dict(best_state["model_state_dict"])
    trained_probes = eval_neural_probes(model, tok, device)
    test_loss = eval_loss(model, test_items, device)
    best_sha = hashlib.sha256(best_ckpt.read_bytes()).hexdigest()

    summary = {
        "mission": "NR-077.3",
        "epochs_completed": len(log_lines),
        "total_optimizer_updates": opt_updates,
        "baseline_val_loss": baseline_val_loss,
        "best_val_loss": best_val,
        "test_loss": test_loss,
        "peak_vram_mb": peak_vram_mb,
        "duration_sec": round(time.time() - t_start, 2),
        "best_checkpoint_path": str(best_ckpt.relative_to(PROJECT_ROOT)),
        "best_checkpoint_sha256": best_sha,
    }
    (OUT_DIR / "NR077_3_TRAINING_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_DIR / "NR077_3_BASELINE_COMPARISON.json").write_text(
        json.dumps({"baseline_neural_probes": baseline_probes, "trained_neural_probes": trained_probes}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (OUT_DIR / "NR077_3_TEST_EVALUATION.json").write_text(
        json.dumps({"test_loss": test_loss, "test_items": len(test_items), "trained_neural_probes": trained_probes}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"DONE: best_val={best_val} test_loss={test_loss} probes_before={baseline_probes['passed']}/{baseline_probes['total']} probes_after={trained_probes['passed']}/{trained_probes['total']} peak_vram_mb={peak_vram_mb}")


if __name__ == "__main__":
    main()
