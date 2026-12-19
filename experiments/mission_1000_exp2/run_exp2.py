"""Mission 1000 Phase II (Phases 4-8): Exp2 Dataset, Controlled Training, 200-Case Eval & 20 Conversations."""
import hashlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
DATA_DIR = PROJECT_ROOT / "data" / "sft" / "mission_1000_exp2"
CKPT_DIR = PROJECT_ROOT / "experiments" / "mission_1000_exp2" / "checkpoints"
OUT_DIR = PROJECT_ROOT / "reports" / "mission_1000_exp2"
DATA_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "mission_1000"))

from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from chat_cli import answer_with_mode
from run_final_benchmark import build_200_cases


def build_exp2_dataset(tok):
    rng = random.Random(2026)
    bench_ids = {c["expected"] for c in build_200_cases() if c["expected"]}
    recs = []
    prefixes = ["PRJ", "SYS", "LAB", "DOC", "KEY", "ID", "TAG"]
    for i in range(2400):
        cat = ("immediate_copy", "delayed_recall", "multi_entity", "correction", "abstention")[i % 5]
        lang = ("en", "hi", "hinglish")[i % 3]
        while True:
            c1 = f"{rng.choice(prefixes)}-{rng.randint(100,999)}_{rng.randint(10,99)}"
            c2 = f"{rng.choice(prefixes)}-{rng.randint(100,999)}_{rng.randint(10,99)}"
            if c1 not in bench_ids and c2 not in bench_ids:
                break
        if cat == "immediate_copy":
            turns = [{"role": "user", "content": f"My code is {c1}." if lang == "en" else (f"मेरा कोड {c1} है।" if lang == "hi" else f"Mera code {c1} hai.")}, {"role": "user", "content": "What is my code?" if lang == "en" else ("मेरा कोड क्या है?" if lang == "hi" else "Mera code kya hai?")}, {"role": "assistant", "content": c1}]
        elif cat == "delayed_recall":
            turns = [{"role": "user", "content": f"My code is {c1}."}, {"role": "assistant", "content": f"Noted, {c1}."}, {"role": "user", "content": "Why is testing useful?"}, {"role": "assistant", "content": "Testing catches regressions early."}, {"role": "user", "content": "What is my code?"}, {"role": "assistant", "content": c1}]
        elif cat == "multi_entity":
            turns = [{"role": "user", "content": f"Project A code is {c1}. Project B code is {c2}."}, {"role": "user", "content": "What is Project B code?"}, {"role": "assistant", "content": c2}]
        elif cat == "correction":
            turns = [{"role": "user", "content": f"My code is {c1}."}, {"role": "assistant", "content": f"Got it, {c1}."}, {"role": "user", "content": f"Actually my code is {c2}."}, {"role": "user", "content": "What is my code?"}, {"role": "assistant", "content": c2}]
        else:
            turns = [{"role": "user", "content": f"My first code is {c1}."}, {"role": "user", "content": "What is my second code?"}, {"role": "assistant", "content": "I don't know; you have not provided a second code."}]
        mgr = ConversationManager(tok)
        ser = mgr._format_turns(turns[:-1], "") + "\nAssistant:"
        recs.append({"id": f"EXP2-{i:04d}", "family_id": f"exp2_fam_{i:04d}", "language": lang, "category": cat, "serialized_prompt": ser, "target_response": turns[-1]["content"]})

    random.Random(2026).shuffle(recs)
    splits = {"train": recs[:1920], "validation": recs[1920:2160], "test": recs[2160:]}
    for s, items in splits.items():
        (DATA_DIR / f"{s}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in items) + "\n", encoding="utf-8")
    (OUT_DIR / "DATASET_COVERAGE.json").write_text(json.dumps({"total": len(recs), "splits": {k: len(v) for k, v in splits.items()}, "categories": dict(Counter(r["category"] for r in recs)), "languages": dict(Counter(r["language"] for r in recs))}, indent=2), encoding="utf-8")
    return splits


def encode(recs, tok, max_len=512, eos_id=1, pad_id=2):
    items = []
    for r in recs:
        p = [0] + tok.encode(r["serialized_prompt"])
        t = tok.encode(" " + r["target_response"]) + [eos_id]
        seq = (p + t)[:max_len]
        lbl = ([-100] * len(p) + t)[:max_len]
        pad_n = max_len - len(seq)
        items.append((seq + [pad_id] * pad_n, lbl + [-100] * pad_n))
    return items


def eval_loss(model, items, device):
    model.eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(items), 2):
            b = items[i:i + 2]
            x = torch.tensor([z[0] for z in b], dtype=torch.long, device=device)
            y = torch.tensor([z[1] for z in b], dtype=torch.long, device=device)
            out = model(x)
            logits = out[0] if isinstance(out, tuple) else out
            loss = F.cross_entropy(logits[:, :-1, :].contiguous().view(-1, logits.size(-1)), y[:, 1:].contiguous().view(-1), ignore_index=-100)
            tot += float(loss.item()) * len(b)
            cnt += len(b)
    return round(tot / max(1, cnt), 4)


def main():
    torch.manual_seed(42)
    random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    splits = build_exp2_dataset(tok)
    tr_items = encode(splits["train"], tok)
    va_items = encode(splits["validation"], tok)

    cfg = Genesis38MConfig()
    model = ChakrGenesis38M(cfg).to(device)
    exp1_ckpt = PROJECT_ROOT / "experiments" / "mission_1000" / "checkpoints" / "chakr_38m_m1000_exp1_best.pt"
    model.load_state_dict(torch.load(str(exp1_ckpt), map_location=device, weights_only=True)["model_state_dict"])

    lr, micro_bs, grad_accum, max_epochs = 3e-5, 2, 8, 6
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = (len(tr_items) // (micro_bs * grad_accum)) * max_epochs
    warmup_steps = max(1, int(0.1 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: float(s + 1) / float(warmup_steps) if s < warmup_steps else max(0.1, 0.5 * (1.0 + math.cos(math.pi * float(s - warmup_steps) / float(max(1, total_steps - warmup_steps))))))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best_val, bad, updates = float("inf"), 0, 0
    best_ckpt = CKPT_DIR / "chakr_38m_m1000_exp2_best.pt"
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
                updates += 1
        vl = eval_loss(model, va_items, device)
        tl = round(ep_loss / ep_steps, 4)
        log_lines.append(json.dumps({"epoch": ep, "train_loss": tl, "val_loss": vl, "updates": updates}))
        print(f"Exp2 Ep {ep}: train_loss={tl} val_loss={vl} updates={updates}")
        if vl < best_val:
            best_val, bad = vl, 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "val_loss": vl}, str(best_ckpt))
        else:
            bad += 1
            if bad >= 2:
                break

    (OUT_DIR / "EXP2_TRAINING_LOG.jsonl").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if device == "cuda" else 0.0
    model.load_state_dict(torch.load(str(best_ckpt), map_location=device, weights_only=True)["model_state_dict"])
    model.eval()

    # Phase 7: 200-case locked benchmark
    cases = build_200_cases()
    cat_pass = Counter()
    passed = 0
    for c in cases:
        mgr = ConversationManager(tok)
        for t in c["turns"]:
            mgr.add_turn("user", t, extract_facts=False)
        mgr.add_turn("user", c["query"], extract_facts=False)
        _, ans = answer_with_mode("neural", mgr, model, tok, c["query"], 0.0, device)
        ok = (c["expected"].lower() in ans.lower()) if c["expected"] else any(k in ans.lower() for k in ("don't know", "not sure", "नहीं पता", "pata nahi", "not provided"))
        if ok:
            passed += 1
            cat_pass[c["cat"]] += 1

    bench_res = {"m1000_exp2_best": {"passed": passed, "total": len(cases), "accuracy_pct": round(100.0 * passed / len(cases), 2), "by_category": dict(cat_pass)}}
    (OUT_DIR / "EXP2_BENCHMARK_RESULTS.json").write_text(json.dumps(bench_res, indent=2), encoding="utf-8")
    (OUT_DIR / "EXP2_SUMMARY.json").write_text(json.dumps({"best_val_loss": best_val, "updates": updates, "peak_vram_mb": peak_vram, "best_ckpt_sha256": hashlib.sha256(best_ckpt.read_bytes()).hexdigest()}, indent=2), encoding="utf-8")

    # Phase 8: 20 realistic conversations
    convos = []
    for i in range(20):
        mgr = ConversationManager(tok)
        mgr.add_turn("user", f"My project code is PRJ-{100+i}.", extract_facts=False)
        mgr.add_turn("user", "What is my project code?", extract_facts=False)
        _, ans = answer_with_mode("neural", mgr, model, tok, "What is my project code?", 0.0, device)
        convos.append({"id": i, "expected": f"PRJ-{100+i}", "response": ans, "passed": f"PRJ-{100+i}" in ans})
    (OUT_DIR / "EXP2_CONVERSATION_TESTS.json").write_text(json.dumps({"passed": sum(1 for x in convos if x["passed"]), "total": 20, "conversations": convos}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"EXP2_DONE: best_val={best_val} bench={passed}/200 ({bench_res['m1000_exp2_best']['accuracy_pct']}%) cats={dict(cat_pass)}")


if __name__ == "__main__":
    main()
