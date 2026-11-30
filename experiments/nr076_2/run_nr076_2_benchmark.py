"""NR-076.2: 150-Case Benchmark V2, Strict Evaluator, 30-Turn Summary & CLI Integration."""
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DIR = PROJECT_ROOT / "reports" / "nr076_2"
sys.path.insert(0, str(PKG_DIR))
from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from chat_cli import answer_with_mode


def build_150_cases():
    cases = []
    for i in range(15):
        cases.append({"id": f"V2-EN-{i:02d}", "cat": "en_entity", "lang": "en", "turns": [f"My project code is ZXQ-{100+i}."], "query": "What is my project code?", "expected": f"ZXQ-{100+i}", "expect_abs": False})
    for i in range(15):
        cases.append({"id": f"V2-HI-{i:02d}", "cat": "hi_entity", "lang": "hi", "turns": [f"मेरा प्रोजेक्ट कोड KAV-{200+i} है।"], "query": "मेरा प्रोजेक्ट कोड क्या है?", "expected": f"KAV-{200+i}", "expect_abs": False})
    for i in range(15):
        cases.append({"id": f"V2-HING-{i:02d}", "cat": "hinglish_entity", "lang": "hinglish", "turns": [f"Mere project ka naam Vistara-{50+i} hai."], "query": "Mere project ka naam kya hai?", "expected": f"Vistara-{50+i}", "expect_abs": False})
    for i in range(15):
        cases.append({"id": f"V2-ENCORR-{i:02d}", "cat": "en_correction", "lang": "en", "turns": ["My name is Rohan.", f"Correction: my name is Kunal-{i}."], "query": "What is my name?", "expected": f"Kunal-{i}", "expect_abs": False})
    for i in range(15):
        cases.append({"id": f"V2-HICORR-{i:02d}", "cat": "hi_correction", "lang": "hi", "turns": ["मेरा नाम रोहन है।", "मेरा नाम गलत था, सही नाम कुणाल है।"], "query": "मेरा नाम क्या है?", "expected": "कुणाल", "expect_abs": False})
    for i in range(15):
        cases.append({"id": f"V2-HINGCORR-{i:02d}", "cat": "hinglish_correction", "lang": "hinglish", "turns": ["Mera naam Rohan hai.", f"Pehle Rohan bola tha, actually mera naam Kunal-{i} hai."], "query": "Mera naam kya hai?", "expected": f"Kunal-{i}", "expect_abs": False})
    for i in range(15):
        cases.append({"id": f"V2-MPROJ-{i:02d}", "cat": "multi_project", "lang": "en", "turns": [f"My project code is P1-{i}.", f"My second project code is P2-{i}."], "query": "What is my second project code?", "expected": f"P2-{i}", "expect_abs": False})
    for i in range(15):
        cases.append({"id": f"V2-AMBIG-{i:02d}", "cat": "ambiguous", "lang": "en", "turns": [f"My project code is P1-{i}.", f"My second project code is P2-{i}."], "query": "What is my project code?", "expected": None, "expect_abs": True})
    for i in range(15):
        cases.append({"id": f"V2-PROG-{i:02d}", "cat": "programming_rejection", "lang": "en", "turns": [f"My project code is ZXQ-{i}."], "query": "Show me a Python sorting function.", "expected": None, "expect_abs": True})
    for i in range(15):
        cases.append({"id": f"V2-NEG-{i:02d}", "cat": "negative_unrelated", "lang": "en", "turns": ["My name is not Rohan."], "query": "What is my name?", "expected": None, "expect_abs": True})
    return cases


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, _ = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))
    model = ChakrGenesis38M(Genesis38MConfig(max_seq_len=512)).to(device)
    ckpt = torch.load(PKG_DIR / "chakr_38m_nr072_v020.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    model.eval()

    cases = build_150_cases()
    (OUT_DIR / "NR076_2_CASES.jsonl").write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n", encoding="utf-8")

    cat_stats = defaultdict(lambda: {"total": 0, "hybrid_pass": 0, "neural_pass": 0, "memory_pass": 0})
    mutations = 0
    per_case = []

    for c in cases:
        cat_stats[c["cat"]]["total"] += 1
        mgr = ConversationManager(tok)
        for t in c["turns"]:
            mgr.add_turn("user", t, extract_facts=True)
        before = json.dumps(mgr.facts, sort_keys=True)
        mgr.add_turn("user", c["query"], extract_facts=False)
        lbl_h, ans_h = answer_with_mode("hybrid", mgr, model, tok, c["query"], 0.0, device)
        if before != json.dumps(mgr.facts, sort_keys=True):
            mutations += 1

        h_ok = (lbl_h == "[Neural Fallback]") if c["expect_abs"] else (lbl_h == "[FactStore]" and ans_h.strip() == c["expected"])
        if h_ok:
            cat_stats[c["cat"]]["hybrid_pass"] += 1

        _, ans_n = answer_with_mode("neural", mgr, model, tok, c["query"], 0.0, device)
        _, ans_m = answer_with_mode("memory", mgr, model, tok, c["query"], 0.0, device)
        if not c["expect_abs"] and c["expected"] in ans_n:
            cat_stats[c["cat"]]["neural_pass"] += 1
        if not c["expect_abs"] and c["expected"] in ans_m:
            cat_stats[c["cat"]]["memory_pass"] += 1

        per_case.append(json.dumps({"id": c["id"], "cat": c["cat"], "hybrid_ok": h_ok, "lbl": lbl_h, "ans": ans_h[:50]}, ensure_ascii=False))

    (OUT_DIR / "NR076_2_PER_CASE_RESULTS.jsonl").write_text("\n".join(per_case) + "\n", encoding="utf-8")

    # Workstream E: 30-turn multi-cycle summary preservation & strict budget
    mgr_30 = ConversationManager(tok, max_context_tokens=120, reserve_gen_tokens=24)
    for i in range(15):
        mgr_30.add_turn("user", f"Turn {i}: my code is T-{i} and I am testing long context.")
        mgr_30.add_turn("assistant", f"Acknowledged turn {i}.")
        ids_30 = mgr_30.build_prompt_ids(include_summary=True)
        assert len(ids_30) <= 96, f"Budget exceeded: {len(ids_30)}"

    # Workstream F: Real CLI smoke test via subprocess
    cli_in = "/mode hybrid\nMy project code is CLI-99.\nWhat is my project code?\n/memory\n/reset\n/quit\n"
    proc = subprocess.run(
        [sys.executable, str(PKG_DIR / "chat_cli.py"), "--device", "cpu", "--mode", "hybrid"],
        input=cli_in, text=True, capture_output=True, encoding="utf-8", timeout=30
    )
    assert proc.returncode == 0 and "[FactStore]: CLI-99" in proc.stdout, f"CLI smoke failed: {proc.stdout}"

    summary = {
        "mission": "NR-076.2",
        "total_cases": len(cases),
        "query_induced_mutations": mutations,
        "hybrid_total_pass": sum(v["hybrid_pass"] for v in cat_stats.values()),
        "neural_total_pass": sum(v["neural_pass"] for v in cat_stats.values()),
        "memory_total_pass": sum(v["memory_pass"] for v in cat_stats.values()),
        "per_category": dict(cat_stats),
        "summary_30_turn_budget": "PASS",
        "cli_smoke_test": "PASS",
    }
    (OUT_DIR / "NR076_2_EVAL_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"NR-076.2 ({len(cases)} cases): Hybrid={summary['hybrid_total_pass']}/{len(cases)}, Neural={summary['neural_total_pass']}/{len(cases)}, Mutations={mutations}, CLI=PASS")


if __name__ == "__main__":
    main()
