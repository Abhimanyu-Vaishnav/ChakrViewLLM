"""NR-074 Phase 4: Fair 3-System Comparison on 120-Case Factual Retention Benchmark."""
import json
import sys
import time
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(PKG_DIR))
from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from chat_cli import generate_reply


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, _ = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))
    model = ChakrGenesis38M(Genesis38MConfig(max_seq_len=512)).to(device)
    ckpt = torch.load(PKG_DIR / "chakr_38m_nr072_v020.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    model.eval()

    cases = json.loads((PROJECT_ROOT / "reports" / "nr074" / "NR074_BENCHMARK.json").read_text(encoding="utf-8"))["cases"]

    sys_a_exact, sys_b_exact, sys_c_exact = 0, 0, 0
    sys_a_stale, sys_c_stale = 0, 0
    t0 = time.time()

    for c in cases:
        turns = c["turns"]
        exp = c["expected"]
        stale = c.get("stale")

        # System A: Pure Neural (no fact store)
        prompt_txt = "".join(f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['content']}\n" for t in turns) + "Assistant: "
        ids_a = ([0] + tokenizer.encode(prompt_txt))[-416:]
        out_a = generate_reply(model, tokenizer, ids_a, max_new_tokens=32, temperature=0.0, device=str(device))
        if exp.lower() in out_a.lower():
            sys_a_exact += 1
        elif stale and stale.lower() in out_a.lower():
            sys_a_stale += 1

        # System B: Runtime ConversationManager (summary/budget)
        mgr = ConversationManager(tokenizer)
        for t in turns:
            mgr.add_turn(t["role"], t["content"])
        ids_b = mgr.build_prompt_ids()
        out_b = generate_reply(model, tokenizer, ids_b, max_new_tokens=32, temperature=0.0, device=str(device))
        if exp.lower() in out_b.lower():
            sys_b_exact += 1

        # System C: Hybrid (Runtime Fact Store + Neural Fallback)
        fact_ans = mgr.query_fact_store(turns[-1]["content"])
        out_c = fact_ans if fact_ans is not None else out_b
        if exp.lower() in out_c.lower():
            sys_c_exact += 1
        elif stale and stale.lower() in out_c.lower():
            sys_c_stale += 1

    dt = time.time() - t0
    n = len(cases)
    res = {
        "mission": "NR-074",
        "total_cases": n,
        "duration_sec": round(dt, 2),
        "system_a_pure_neural": {"exact": sys_a_exact, "pct": round(sys_a_exact / n * 100, 2), "stale": sys_a_stale},
        "system_b_runtime_memory": {"exact": sys_b_exact, "pct": round(sys_b_exact / n * 100, 2)},
        "system_c_hybrid_deterministic": {"exact": sys_c_exact, "pct": round(sys_c_exact / n * 100, 2), "stale": sys_c_stale},
    }
    (PROJECT_ROOT / "reports" / "nr074" / "NR074_RUNTIME_VALIDATION.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"3-System Comparison ({n} cases, {dt:.1f}s): PureNeural={sys_a_exact}/{n} ({res['system_a_pure_neural']['pct']}%), RuntimeMem={sys_b_exact}/{n} ({res['system_b_runtime_memory']['pct']}%), Hybrid={sys_c_exact}/{n} ({res['system_c_hybrid_deterministic']['pct']}%)")


if __name__ == "__main__":
    main()
