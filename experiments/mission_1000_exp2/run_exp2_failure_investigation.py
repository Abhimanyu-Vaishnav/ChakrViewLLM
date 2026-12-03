"""Mission 1000 Exp2 Failure Investigation (Phases 1-6, Inference-Only)."""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
DATA_DIR = PROJECT_ROOT / "data" / "sft" / "mission_1000_exp2"
OUT_DIR = PROJECT_ROOT / "reports" / "mission_1000_exp2"
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "mission_1000"))

from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from chat_cli import answer_with_mode
from run_final_benchmark import build_200_cases


def phase1_2_target_dist(tok):
    recs = [json.loads(l) for s in ("train", "validation", "test") for l in (DATA_DIR / f"{s}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    targets = [r["target_response"] for r in recs]
    tok_lens = [len(tok.encode(" " + t)) for t in targets]
    top_targets = Counter(targets).most_common(5)
    out = {
        "total_records": len(recs),
        "unique_targets": len(set(targets)),
        "category_counts": dict(Counter(r["category"] for r in recs)),
        "language_counts": dict(Counter(r["language"] for r in recs)),
        "avg_target_tokens": round(statistics.mean(tok_lens), 2),
        "median_target_tokens": statistics.median(tok_lens),
        "top_5_most_frequent_targets": [{"target": t, "count": c} for t, c in top_targets],
    }
    (OUT_DIR / "EXP2_TARGET_DISTRIBUTION.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def phase3_loss_audit(model, tok, device):
    val_recs = [json.loads(l) for l in (DATA_DIR / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cat_losses = {}
    for cat in ("abstention", "immediate_copy", "delayed_recall", "multi_entity", "correction"):
        sub = [r for r in val_recs if r["category"] == cat][:20]
        tot = 0.0
        for r in sub:
            p = [0] + tok.encode(r["serialized_prompt"])
            t = tok.encode(" " + r["target_response"]) + [1]
            x = torch.tensor([p + t], dtype=torch.long, device=device)
            y = torch.tensor([[-100] * len(p) + t], dtype=torch.long, device=device)
            with torch.no_grad():
                out = model(x)
                logits = out[0] if isinstance(out, tuple) else out
                loss = F.cross_entropy(logits[:, :-1, :].contiguous().view(-1, logits.size(-1)), y[:, 1:].contiguous().view(-1), ignore_index=-100)
                tot += float(loss.item())
        cat_losses[cat] = round(tot / max(1, len(sub)), 4)
    out = {"validation_loss_by_category": cat_losses, "eos_id": 1, "pad_id": 2, "label_shift": "logits[:, :-1] vs labels[:, 1:]"}
    (OUT_DIR / "EXP2_LOSS_AUDIT.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def phase4_5_raw_and_logits(model, tok, device):
    cases = build_200_cases()
    raw = []
    abstention_rate = 0
    for c in cases:
        mgr = ConversationManager(tok)
        for t in c["turns"]:
            mgr.add_turn("user", t, extract_facts=False)
        mgr.add_turn("user", c["query"], extract_facts=False)
        _, ans = answer_with_mode("neural", mgr, model, tok, c["query"], 0.0, device)
        is_abs = any(k in ans.lower() for k in ("don't know", "not sure", "नहीं पता", "pata nahi", "not provided"))
        if is_abs:
            abstention_rate += 1
        ok = (c["expected"].lower() in ans.lower()) if c["expected"] else is_abs
        raw.append({"id": c["id"], "cat": c["cat"], "expected": c["expected"], "response": ans, "is_abstention": is_abs, "passed": ok})
    (OUT_DIR / "EXP2_RAW_RESPONSE_ANALYSIS.json").write_text(json.dumps({"abstention_responses": abstention_rate, "total": len(cases), "sample_20": raw[:20]}, indent=2, ensure_ascii=False), encoding="utf-8")

    # Logit diagnostics on 1 immediate_copy case
    mgr = ConversationManager(tok)
    mgr.add_turn("user", "My code is CV-54321.", extract_facts=False)
    mgr.add_turn("user", "What is my code?", extract_facts=False)
    ids = mgr.build_prompt_ids(include_summary=False)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(x)
        if isinstance(logits, tuple):
            logits = logits[0]
        probs = F.softmax(logits[0, -1, :], dim=-1)
        tp, ti = torch.topk(probs, 10)
        top10 = [{"token": tok.decode([int(i)]), "prob": round(float(p), 4)} for p, i in zip(tp, ti)]
    (OUT_DIR / "EXP2_LOGIT_DIAGNOSTICS.json").write_text(json.dumps({"query": "My code is CV-54321. What is my code?", "top10_next_tokens": top10}, indent=2, ensure_ascii=False), encoding="utf-8")
    return abstention_rate


def phase6_convo_audit():
    data = json.loads((OUT_DIR / "EXP2_CONVERSATION_TESTS.json").read_text(encoding="utf-8"))
    convos = data["conversations"]
    unnecessary_abs = sum(1 for c in convos if "don't know" in c["response"].lower() or "not provided" in c["response"].lower())
    out = {"total": len(convos), "correct_recall": data["passed"], "unnecessary_abstention": unnecessary_abs}
    (OUT_DIR / "EXP2_CONVERSATION_AUDIT.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    cfg = Genesis38MConfig()
    model = ChakrGenesis38M(cfg).to(device)
    ckpt = PROJECT_ROOT / "experiments" / "mission_1000_exp2" / "checkpoints" / "chakr_38m_m1000_exp2_best.pt"
    model.load_state_dict(torch.load(str(ckpt), map_location=device, weights_only=True)["model_state_dict"])
    model.eval()

    p12 = phase1_2_target_dist(tok)
    p3 = phase3_loss_audit(model, tok, device)
    abs_cnt = phase4_5_raw_and_logits(model, tok, device)
    p6 = phase6_convo_audit()
    print(f"DIST: top1={p12['top_5_most_frequent_targets'][0]} | VAL_LOSS_BY_CAT={p3['validation_loss_by_category']} | RAW_ABS={abs_cnt}/200 | CONVO_UNNEC_ABS={p6['unnecessary_abstention']}/20")


if __name__ == "__main__":
    main()
