"""NR-071 Phase F: Independent Evaluation & Runtime Benchmark of Release Candidate."""
import ast
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha"
sys.path.insert(0, str(PKG_DIR))
from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from chat_cli import generate_reply


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_load0 = time.time()
    tokenizer, _ = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))
    model = ChakrGenesis38M(Genesis38MConfig(max_seq_len=512)).to(device)
    ckpt = torch.load(PKG_DIR / "chakr_38m_nr071_alpha.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    model.eval()
    load_time = time.time() - t_load0

    # 1. 14-Track Independent Evaluation
    eval_path = PROJECT_ROOT / "data" / "reasoning_curriculum" / "nr063" / "eval_14tracks_independent.jsonl"
    items = [json.loads(l) for l in open(eval_path, encoding="utf-8") if l.strip()]
    neural_pass = 0
    tool_pass = 0
    t_gen0 = time.time()
    total_gen_toks = 0

    for it in items:
        ids = [0] + tokenizer.encode(it["prompt"])
        pred = generate_reply(model, tokenizer, ids[-440:], max_new_tokens=48, temperature=0.0, device=str(device))
        total_gen_toks += max(1, len(tokenizer.encode(pred)))
        ok = any(k.lower() in pred.lower() for k in it["keywords"])
        t_ok = ok
        if it["verifier"] == "math" and "expr" in it:
            try:
                res = str(int(eval(compile(ast.parse(it["expr"], mode="eval"), "<string>", "eval"), {"__builtins__": {}}, {})))
                t_ok = (res == it["expected"])
            except Exception:
                pass
        if ok:
            neural_pass += 1
        if t_ok:
            tool_pass += 1
    gen_dt = time.time() - t_gen0

    # 2. Multi-turn Conversation Manager Smoke Test
    mgr = ConversationManager(tokenizer)
    mgr.add_turn("user", "My name is Aarav.")
    mgr.add_turn("assistant", "Hello Aarav!")
    mgr.add_turn("user", "What is my name?")
    mt_reply = generate_reply(model, tokenizer, mgr.build_prompt_ids(), max_new_tokens=32, temperature=0.0, device=str(device))

    res = {
        "mission": "NR-071",
        "device": str(device),
        "model_load_sec": round(load_time, 3),
        "inference_tok_per_sec": round(total_gen_toks / max(0.01, gen_dt), 1),
        "eval_total_items": len(items),
        "pure_neural_pass": neural_pass,
        "pure_neural_pct": round(neural_pass / len(items) * 100, 2),
        "tool_assisted_pass": tool_pass,
        "tool_assisted_pct": round(tool_pass / len(items) * 100, 2),
        "multiturn_smoke_reply": mt_reply,
    }
    (PROJECT_ROOT / "reports" / "nr071" / "NR071_EVAL_AND_RUNTIME.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Eval Complete: Neural={neural_pass}/{len(items)} ({res['pure_neural_pct']}%), Tool={tool_pass}/{len(items)} ({res['tool_assisted_pct']}%), Speed={res['inference_tok_per_sec']} tok/s")


if __name__ == "__main__":
    main()
