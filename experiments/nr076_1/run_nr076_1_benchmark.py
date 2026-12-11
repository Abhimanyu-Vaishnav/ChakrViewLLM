"""NR-076.1 Phases 4-9: 120-Case Benchmark, Query Isolation, Exact Evaluator & Unit Tests."""
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DIR = PROJECT_ROOT / "reports" / "nr076_1"
sys.path.insert(0, str(PKG_DIR))
from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from chat_cli import answer_with_mode


def build_120_cases():
    cases = []
    # 1. English entity recall (15)
    for i in range(15):
        c = f"ZXQ-{100+i}"
        cases.append({"id": f"EN-{i:02d}", "cat": "en_entity", "lang": "en", "turns": [f"My project code is {c}."], "query": "What is my project code?", "expected": c, "expect_abs": False})
    # 2. Hindi entity recall (15)
    for i in range(15):
        c = f"KAV-{200+i}"
        cases.append({"id": f"HI-{i:02d}", "cat": "hi_entity", "lang": "hi", "turns": [f"मेरा प्रोजेक्ट कोड {c} है।"], "query": "मेरा प्रोजेक्ट कोड क्या है?", "expected": c, "expect_abs": False})
    # 3. Hinglish entity recall (15)
    for i in range(15):
        c = f"Vistara-{50+i}"
        cases.append({"id": f"HING-{i:02d}", "cat": "hinglish_entity", "lang": "hinglish", "turns": [f"Mere project ka naam {c} hai."], "query": "Mere project ka naam kya hai?", "expected": c, "expect_abs": False})
    # 4. English corrections (10)
    for i in range(10):
        cases.append({"id": f"ENCORR-{i:02d}", "cat": "en_correction", "lang": "en", "turns": ["My name is Rohan.", f"Correction: my name is Kunal-{i}."], "query": "What is my name?", "expected": f"Kunal-{i}", "expect_abs": False})
    # 5. Hindi corrections (10)
    for i in range(10):
        cases.append({"id": f"HICORR-{i:02d}", "cat": "hi_correction", "lang": "hi", "turns": ["मेरा नाम रोहन है।", "मेरा नाम गलत था, सही नाम कुणाल है।"], "query": "मेरा नाम क्या है?", "expected": "कुणाल", "expect_abs": False})
    # 6. Hinglish corrections (10)
    for i in range(10):
        cases.append({"id": f"HINGCORR-{i:02d}", "cat": "hinglish_correction", "lang": "hinglish", "turns": ["Mera naam Rohan hai.", f"Pehle Rohan bola tha, actually mera naam Kunal-{i} hai."], "query": "Mera naam kya hai?", "expected": f"Kunal-{i}", "expect_abs": False})
    # 7. Multi-project disambiguation (15)
    for i in range(15):
        c1, c2 = f"P1-{i}", f"P2-{i}"
        cases.append({"id": f"MPROJ-{i:02d}", "cat": "multi_project", "lang": "en", "turns": [f"My project code is {c1}.", f"My second project code is {c2}."], "query": "What is my second project code?", "expected": c2, "expect_abs": False})
    # 8. Ambiguous questions (10)
    for i in range(10):
        cases.append({"id": f"AMBIG-{i:02d}", "cat": "ambiguous", "lang": "en", "turns": [f"My project code is P1-{i}.", f"My second project code is P2-{i}."], "query": "What is my project code?", "expected": None, "expect_abs": True})
    # 9. Programming-code rejection (10)
    for i in range(10):
        cases.append({"id": f"PROG-{i:02d}", "cat": "programming_rejection", "lang": "en", "turns": [f"My project code is ZXQ-{i}."], "query": "Show me a Python sorting function.", "expected": None, "expect_abs": True})
    # 10. Negative & unrelated statements (10)
    for i in range(10):
        cases.append({"id": f"NEG-{i:02d}", "cat": "negative_unrelated", "lang": "en", "turns": ["My name is not Rohan."], "query": "What is my name?", "expected": None, "expect_abs": True})
    return cases


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, _ = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))
    model = ChakrGenesis38M(Genesis38MConfig(max_seq_len=512)).to(device)
    ckpt = torch.load(PKG_DIR / "chakr_38m_nr072_v020.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    model.eval()

    cases = build_120_cases()
    (OUT_DIR / "NR076_1_CASES.jsonl").write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n", encoding="utf-8")

    cat_stats = defaultdict(lambda: {"total": 0, "hybrid_pass": 0, "neural_pass": 0, "memory_pass": 0})
    mutations = 0
    per_case_lines = []

    for c in cases:
        cat_stats[c["cat"]]["total"] += 1
        # Hybrid evaluation with strict query isolation
        mgr = ConversationManager(tok)
        for t in c["turns"]:
            mgr.add_turn("user", t, extract_facts=True)
        facts_before = json.dumps(mgr.facts, sort_keys=True)
        mgr.add_turn("user", c["query"], extract_facts=False)
        lbl_h, ans_h = answer_with_mode("hybrid", mgr, model, tok, c["query"], 0.0, device)
        facts_after = json.dumps(mgr.facts, sort_keys=True)
        if facts_before != facts_after:
            mutations += 1

        if c["expect_abs"]:
            h_ok = (lbl_h == "[Neural Fallback]")
        else:
            h_ok = (lbl_h == "[FactStore]" and ans_h.strip() == c["expected"])
        if h_ok:
            cat_stats[c["cat"]]["hybrid_pass"] += 1

        # Neural & Memory+Neural
        _, ans_n = answer_with_mode("neural", mgr, model, tok, c["query"], 0.0, device)
        _, ans_m = answer_with_mode("memory", mgr, model, tok, c["query"], 0.0, device)
        if not c["expect_abs"] and c["expected"] in ans_n:
            cat_stats[c["cat"]]["neural_pass"] += 1
        if not c["expect_abs"] and c["expected"] in ans_m:
            cat_stats[c["cat"]]["memory_pass"] += 1

        per_case_lines.append(json.dumps({"id": c["id"], "cat": c["cat"], "hybrid_ok": h_ok, "lbl": lbl_h, "ans": ans_h[:60]}, ensure_ascii=False))

    (OUT_DIR / "NR076_1_PER_CASE_RESULTS.jsonl").write_text("\n".join(per_case_lines) + "\n", encoding="utf-8")

    # Unit tests: summary preservation, strict budget, export/import, reset
    mgr_s = ConversationManager(tok, max_context_tokens=100, reserve_gen_tokens=20)
    for i in range(6):
        mgr_s.add_turn("user", f"Turn {i} with some extra words to trigger archiving cycle.")
        mgr_s.add_turn("assistant", f"Reply {i} acknowledged.")
        ids_s = mgr_s.build_prompt_ids(include_summary=True)
        assert len(ids_s) <= 80, f"Budget exceeded: {len(ids_s)}"

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "exp.json"
        mgr_s.export_json(str(p))
        mgr_i = ConversationManager(tok)
        mgr_i.import_json(str(p))
        assert len(mgr_i.turns) == 12
        mgr_i.reset()
        assert len(mgr_i.turns) == 0 and len(mgr_i.facts) == 0

    summary = {
        "mission": "NR-076.1",
        "total_cases": len(cases),
        "query_induced_mutations": mutations,
        "hybrid_total_pass": sum(v["hybrid_pass"] for v in cat_stats.values()),
        "neural_total_pass": sum(v["neural_pass"] for v in cat_stats.values()),
        "memory_total_pass": sum(v["memory_pass"] for v in cat_stats.values()),
        "per_category": dict(cat_stats),
        "unit_tests": "PASS",
    }
    (OUT_DIR / "NR076_1_EVAL_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"NR-076.1 Eval ({len(cases)} cases): Hybrid={summary['hybrid_total_pass']}/{len(cases)}, Neural={summary['neural_total_pass']}/{len(cases)}, Mutations={mutations}")


if __name__ == "__main__":
    main()
