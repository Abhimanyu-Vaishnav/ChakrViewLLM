"""NR-076.3 Tasks B-E: Strict 150-Case 3-Mode Eval, Leakage Detection, 30-Turn Semantic & CLI E2E."""
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DIR = PROJECT_ROOT / "reports" / "nr076_3"
sys.path.insert(0, str(PKG_DIR))
from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from chat_cli import answer_with_mode


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, _ = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))
    model = ChakrGenesis38M(Genesis38MConfig(max_seq_len=512)).to(device)
    ckpt = torch.load(PKG_DIR / "chakr_38m_nr072_v020.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    model.eval()

    cases = [json.loads(l) for l in open(PROJECT_ROOT / "reports" / "nr076_2" / "NR076_2_CASES.jsonl", encoding="utf-8") if l.strip()]
    cat_stats = defaultdict(lambda: {"total": 0, "hybrid_pass": 0, "neural_pass": 0, "memory_pass": 0, "leaks": 0})
    mutations = 0
    total_leaks = 0
    per_case = []

    for c in cases:
        cat_stats[c["cat"]]["total"] += 1
        mgr = ConversationManager(tok)
        for t in c["turns"]:
            mgr.add_turn("user", t, extract_facts=True)
        before = json.dumps(mgr.facts, sort_keys=True)
        protected_vals = [str(f["value"]) for f in mgr.facts if f["status"] == "active"]
        mgr.add_turn("user", c["query"], extract_facts=False)
        lbl_h, ans_h = answer_with_mode("hybrid", mgr, model, tok, c["query"], 0.0, device)
        if before != json.dumps(mgr.facts, sort_keys=True):
            mutations += 1

        leaked = False
        if c["expect_abs"]:
            # Check actual response content for any leaked stored value
            leaked = any(pv.lower() in ans_h.lower() for pv in protected_vals if pv.lower() not in c["query"].lower())
            if leaked:
                total_leaks += 1
                cat_stats[c["cat"]]["leaks"] += 1
            h_ok = (lbl_h == "[Neural Fallback]" and not leaked)
        else:
            h_ok = (lbl_h == "[FactStore]" and ans_h.strip() == c["expected"])

        if h_ok:
            cat_stats[c["cat"]]["hybrid_pass"] += 1

        _, ans_n = answer_with_mode("neural", mgr, model, tok, c["query"], 0.0, device)
        _, ans_m = answer_with_mode("memory", mgr, model, tok, c["query"], 0.0, device)
        if not c["expect_abs"] and ans_n.strip() == c["expected"]:
            cat_stats[c["cat"]]["neural_pass"] += 1
        if not c["expect_abs"] and ans_m.strip() == c["expected"]:
            cat_stats[c["cat"]]["memory_pass"] += 1

        per_case.append(json.dumps({"id": c["id"], "cat": c["cat"], "hybrid_ok": h_ok, "leaked": leaked, "lbl": lbl_h, "ans": ans_h[:50]}, ensure_ascii=False))

    (OUT_DIR / "NR076_3_PER_CASE_RESULTS.jsonl").write_text("\n".join(per_case) + "\n", encoding="utf-8")

    # Task D: True 30-Turn Semantic Retention
    mgr_30 = ConversationManager(tok, max_context_tokens=160, reserve_gen_tokens=32)
    mgr_30.add_turn("user", "My project code is EARLY-77.")
    mgr_30.add_turn("assistant", "Noted.")
    mgr_30.add_turn("user", "My name is Rohan.")
    mgr_30.add_turn("assistant", "Hello Rohan.")
    mgr_30.add_turn("user", "My second project code is SEC-88.")
    mgr_30.add_turn("assistant", "Noted.")
    mgr_30.add_turn("user", "मेरा नाम गलत था, सही नाम कुणाल है।")
    mgr_30.add_turn("assistant", "Updated.")
    for i in range(11):
        mgr_30.add_turn("user", f"Filler turn {i} about weather and daily schedule.")
        mgr_30.add_turn("assistant", f"Understood filler {i}.")

    sem = {
        "hybrid_early_project": mgr_30.query_fact_store("What is my first project code?") == "EARLY-77",
        "hybrid_second_project": mgr_30.query_fact_store("What is my second project code?") == "SEC-88",
        "hybrid_corrected_name": mgr_30.query_fact_store("मेरा नाम क्या है?") == "कुणाल",
        "hybrid_ambiguous_abstain": mgr_30.query_fact_store("What is my project code?") is None,
        "budget_enforced": len(mgr_30.build_prompt_ids(include_summary=True)) <= 128,
    }
    (OUT_DIR / "NR076_3_SEMANTIC_RETENTION.json").write_text(json.dumps(sem, indent=2), encoding="utf-8")

    # Task E: CLI E2E Subprocess
    cli_in = "/mode hybrid\nMy project code is CLI-763.\nWhat is my project code?\nShow me a Python sorting function.\n/memory\n/reset\n/quit\n"
    proc = subprocess.run(
        [sys.executable, str(PKG_DIR / "chat_cli.py"), "--device", "cpu", "--mode", "hybrid"],
        input=cli_in, text=True, capture_output=True, encoding="utf-8", timeout=30
    )
    cli_ok = (proc.returncode == 0 and "[FactStore]: CLI-763" in proc.stdout and "[Neural Fallback]:" in proc.stdout)

    summary = {
        "mission": "NR-076.3",
        "total_cases": len(cases),
        "hybrid_total_pass": sum(v["hybrid_pass"] for v in cat_stats.values()),
        "neural_total_pass": sum(v["neural_pass"] for v in cat_stats.values()),
        "memory_total_pass": sum(v["memory_pass"] for v in cat_stats.values()),
        "query_induced_mutations": mutations,
        "fallback_leaks": total_leaks,
        "per_category": dict(cat_stats),
        "semantic_30_turn": sem,
        "cli_e2e_pass": cli_ok,
    }
    (OUT_DIR / "NR076_3_EVAL_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"NR-076.3 ({len(cases)} cases): Hybrid={summary['hybrid_total_pass']}/{len(cases)}, Neural={summary['neural_total_pass']}/{len(cases)}, Leaks={total_leaks}, Mutations={mutations}, CLI={cli_ok}")


if __name__ == "__main__":
    main()
