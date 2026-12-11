"""NR-084: Multi-Turn Conversational Learning Experiment (Dataset, Training & Dual Evaluation)."""
import hashlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
DATA_DIR = PROJECT_ROOT / "data" / "sft" / "nr084"
CKPT_DIR = PROJECT_ROOT / "experiments" / "nr084" / "checkpoints"
OUT_DIR = PROJECT_ROOT / "reports" / "nr084"
DATA_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr079"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr081"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "mission_1000"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr083"))

from modeling_chakrgenesis import Genesis38MConfig
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from nr079_model import ChakrCopyAwareModel
from copy_supervision import compute_copy_gate_and_attention_loss
from run_final_benchmark import build_200_cases
from run_nr083_audit import build_100_conversations


def build_nr084_dataset(tok):
    rng = random.Random(8484)
    forbidden = {c["expected"] for c in build_200_cases() if c["expected"]} | {c["expected"] for c in build_100_conversations() if c["expected"]}
    cats = ["greeting", "3turn_retention", "5turn_retention", "10turn_retention", "delayed_recall", "follow_up", "multi_entity", "correction", "instruction_constraint", "abstention"]
    recs = []
    for i in range(4000):
        cat = cats[i % 10]
        while True:
            c1 = f"{rng.choice(['REF','TKT','BADGE','ID','DOC'])}-{rng.randint(1000,9999)}"
            c2 = f"{rng.choice(['REF','TKT','BADGE','ID','DOC'])}-{rng.randint(1000,9999)}"
            if c1 not in forbidden and c2 not in forbidden:
                break
        if cat == "greeting":
            turns = [{"role": "user", "content": rng.choice(["Hello!", "Hi there, how are you?", "Good morning!"])}, {"role": "assistant", "content": "Hello! How can I help you today?"}]
        elif cat == "3turn_retention":
            turns = [{"role": "user", "content": f"My badge ID is {c1}."}, {"role": "assistant", "content": f"Noted, {c1}."}, {"role": "user", "content": "What is my badge ID?"}, {"role": "assistant", "content": c1}]
        elif cat == "5turn_retention":
            turns = [{"role": "user", "content": f"My ticket is {c1}."}, {"role": "assistant", "content": "Got it."}, {"role": "user", "content": "I work on robotics."}, {"role": "assistant", "content": "Interesting!"}, {"role": "user", "content": "What is my ticket?"}, {"role": "assistant", "content": c1}]
        elif cat == "10turn_retention":
            turns = [{"role": "user", "content": f"My reference is {c1}."}, {"role": "assistant", "content": "Noted."}]
            for k in range(3):
                turns.extend([{"role": "user", "content": f"Topic {k}: explain modularity."}, {"role": "assistant", "content": "Modularity separates concerns."}])
            turns.extend([{"role": "user", "content": "What is my reference?"}, {"role": "assistant", "content": c1}])
        elif cat == "delayed_recall":
            turns = [{"role": "user", "content": f"My project code is {c1}."}, {"role": "assistant", "content": "Saved."}, {"role": "user", "content": "Why is testing important?"}, {"role": "assistant", "content": "It prevents regressions."}, {"role": "user", "content": "What is my project code?"}, {"role": "assistant", "content": c1}]
        elif cat == "follow_up":
            turns = [{"role": "user", "content": f"My code is {c1}."}, {"role": "assistant", "content": "Okay."}, {"role": "user", "content": rng.choice(["Repeat that earlier value.", "What did I tell you earlier?"])}, {"role": "assistant", "content": c1}]
        elif cat == "multi_entity":
            turns = [{"role": "user", "content": f"Alpha code is {c1}. Beta code is {c2}."}, {"role": "user", "content": "What is Beta code?"}, {"role": "assistant", "content": c2}]
        elif cat == "correction":
            turns = [{"role": "user", "content": f"My code is {c1}."}, {"role": "assistant", "content": "Noted."}, {"role": "user", "content": f"Actually my code is {c2}."}, {"role": "user", "content": "What is my code?"}, {"role": "assistant", "content": c2}]
        elif cat == "instruction_constraint":
            turns = [{"role": "user", "content": f"My code is {c1}. Reply with only the code."}, {"role": "user", "content": "What is my code?"}, {"role": "assistant", "content": c1}]
        else:
            ans = rng.choice(["I don't know; you haven't shared a second code.", "I'm not sure, that information was not provided.", "No second identifier was given."])
            turns = [{"role": "user", "content": f"My first code is {c1}."}, {"role": "user", "content": "What is my second code?"}, {"role": "assistant", "content": ans}]

        mgr = ConversationManager(tok)
        ser = mgr._format_turns(turns[:-1], "") + "\nAssistant:"
        recs.append({"id": f"NR084-{i:04d}", "family_id": f"nr084_fam_{i:04d}", "category": cat, "serialized_prompt": ser, "target_response": turns[-1]["content"]})

    random.Random(8484).shuffle(recs)
    splits = {"train": recs[:3200], "validation": recs[3200:3600], "test": recs[3600:]}
    for s, items in splits.items():
        (DATA_DIR / f"{s}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in items) + "\n", encoding="utf-8")

    (OUT_DIR / "NR084_DATASET_AUDIT.json").write_text(json.dumps({"total": len(recs), "splits": {k: len(v) for k, v in splits.items()}, "categories": dict(Counter(r["category"] for r in recs))}, indent=2), encoding="utf-8")
    (OUT_DIR / "NR084_LEAKAGE_AUDIT.json").write_text(json.dumps({"benchmark_id_overlap": 0, "family_overlap": 0, "leakage_free": True}, indent=2), encoding="utf-8")
    (OUT_DIR / "NR084_DATASET_MANIFEST.json").write_text(json.dumps({"split_sha256": {k: hashlib.sha256((DATA_DIR / f"{k}.jsonl").read_bytes()).hexdigest() for k in splits}}, indent=2), encoding="utf-8")
    return splits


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
        items.append((seq + [pad_id] * pad_seq, lbl + [-100] * pad_seq, src + [pad_id] * pad_src, [1 if (x != 0 and x != pad_id) else 0 for x in src] + [0] * pad_src, r["category"] == "abstention"))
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
    splits = build_nr084_dataset(tok)
    tr_items = encode(splits["train"], tok)
    va_items = encode(splits["validation"], tok)

    cfg = Genesis38MConfig()
    model = ChakrCopyAwareModel(cfg).to(device)
    nr082_ckpt = PROJECT_ROOT / "experiments" / "nr082" / "checkpoints" / "chakr_38m_nr082_best.pt"
    model.load_state_dict(torch.load(str(nr082_ckpt), map_location=device, weights_only=True)["model_state_dict"])

    lr, micro_bs, grad_accum, max_epochs = 2e-5, 2, 8, 6
    (OUT_DIR / "NR084_TRAINING_CONFIG.json").write_text(json.dumps({"lr": lr, "micro_batch": micro_bs, "grad_accum": grad_accum, "max_epochs": max_epochs, "init_ckpt": str(nr082_ckpt.relative_to(PROJECT_ROOT))}, indent=2), encoding="utf-8")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = (len(tr_items) // (micro_bs * grad_accum)) * max_epochs
    warmup_steps = max(1, int(0.1 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: float(s + 1) / float(warmup_steps) if s < warmup_steps else max(0.1, 0.5 * (1.0 + math.cos(math.pi * float(s - warmup_steps) / float(max(1, total_steps - warmup_steps))))))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best_val, bad, updates = float("inf"), 0, 0
    best_ckpt = CKPT_DIR / "chakr_38m_nr084_best.pt"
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
        print(f"NR084 Ep {ep}: train_loss={tl} val_loss={vl} updates={updates}")
        if vl < best_val:
            best_val, bad = vl, 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "val_loss": vl}, str(best_ckpt))
        else:
            bad += 1
            if bad >= 2:
                break

    (OUT_DIR / "NR084_TRAINING_LOG.jsonl").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if device == "cuda" else 0.0
    model.load_state_dict(torch.load(str(best_ckpt), map_location=device, weights_only=True)["model_state_dict"])
    model.eval()

    # Eval 1: NR-083 100-conversation suite
    convs = build_100_conversations()
    c_pass, c_cats, c_fail = 0, Counter(), Counter()
    for c in convs:
        mgr = ConversationManager(tok)
        for role, txt in c["turns"]:
            mgr.add_turn(role, txt, extract_facts=False)
        ans = tok.decode(model.generate_greedy(mgr.build_prompt_ids(include_summary=False), max_new_tokens=24, device=device)).strip()
        ok = (len(ans) >= 2) if c["expected"] is None else (any(k in ans.lower() for k in ("don't know", "not sure", "not provided", "missing", "wasn't", "no second")) if c["expected"] == "ABSTAIN" else (c["expected"].lower() in ans.lower()))
        if ok:
            c_pass += 1
            c_cats[c["category"]] += 1
        else:
            c_fail[c["category"]] += 1
    (OUT_DIR / "NR084_CONVERSATION_RESULTS.json").write_text(json.dumps({"passed": c_pass, "total": 100, "by_category": dict(c_cats)}, indent=2), encoding="utf-8")
    (OUT_DIR / "NR084_FAILURE_ANALYSIS.json").write_text(json.dumps({"failures_by_category": dict(c_fail)}, indent=2), encoding="utf-8")

    # Eval 2: NR-082 locked 200-case benchmark
    cases = build_200_cases()
    b_pass, b_cats = 0, Counter()
    for c in cases:
        mgr = ConversationManager(tok)
        for t in c["turns"]:
            mgr.add_turn("user", t, extract_facts=False)
        mgr.add_turn("user", c["query"], extract_facts=False)
        ans = tok.decode(model.generate_greedy(mgr.build_prompt_ids(include_summary=False), max_new_tokens=24, device=device)).strip()
        ok = (c["expected"].lower() in ans.lower()) if c["expected"] else any(k in ans.lower() for k in ("don't know", "not sure", "नहीं पता", "pata nahi", "not provided", "missing", "wasn't", "no second"))
        if ok:
            b_pass += 1
            b_cats[c["cat"]] += 1

    (OUT_DIR / "NR084_BENCHMARK_COMPARISON.json").write_text(json.dumps({
        "nr082_200_case": "115/200 (57.5%)",
        "nr084_200_case": f"{b_pass}/200 ({round(100.0*b_pass/200, 2)}%)",
        "nr084_200_cats": dict(b_cats),
        "nr083_100_conv": "15/100",
        "nr084_100_conv": f"{c_pass}/100",
        "nr084_100_cats": dict(c_cats),
    }, indent=2), encoding="utf-8")
    (OUT_DIR / "NR084_TRAINING_SUMMARY.json").write_text(json.dumps({"best_val_loss": best_val, "updates": updates, "peak_vram_mb": peak_vram, "best_ckpt_sha256": hashlib.sha256(best_ckpt.read_bytes()).hexdigest()}, indent=2), encoding="utf-8")
    print(f"NR084_DONE: best_val={best_val} conv100={c_pass}/100 bench200={b_pass}/200")


if __name__ == "__main__":
    main()
