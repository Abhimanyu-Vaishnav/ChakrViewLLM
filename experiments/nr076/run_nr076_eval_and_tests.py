"""NR-076 Phases 4-7: 60-Case Adversarial Benchmark & 3-Mode Evaluation Matrix."""
import json
import sys
import tempfile
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(PKG_DIR))
from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from chat_cli import answer_with_mode


def build_60_adversarial_cases():
    cases = []
    # 1. Two projects with distinct codes (15 cases)
    for i in range(15):
        c1, c2 = f"ZXQ-{100+i}", f"KAV-{200+i}"
        cases.append({
            "id": f"ADV-2PROJ-{i:02d}", "category": "multi_entity",
            "turns": [f"My project code is {c1}.", f"My second project code is {c2}."],
            "query": "What is my second project code?", "expected": c2, "expect_factstore": True,
        })
    # 2. Ambiguous slot when 2 projects exist (10 cases) -> must NOT guess
    for i in range(10):
        cases.append({
            "id": f"ADV-AMBIG-{i:02d}", "category": "ambiguous_query",
            "turns": [f"My project code is ZXQ-{i}.", f"My second project code is KAV-{i}."],
            "query": "What is my project code?", "expected": None, "expect_factstore": False,
        })
    # 3. Programming code vs project code (10 cases) -> must NOT return project code
    for i in range(10):
        cases.append({
            "id": f"ADV-PROG-{i:02d}", "category": "programming_vs_project",
            "turns": [f"My project code is ZXQ-{300+i}."],
            "query": "Write Python code to sort a list.", "expected": None, "expect_factstore": False,
        })
    # 4. Hindi & Hinglish corrections (15 cases)
    for i in range(15):
        cases.append({
            "id": f"ADV-HICORR-{i:02d}", "category": "hindi_correction",
            "turns": ["मेरा नाम रोहन है।", "मेरा पिछला नाम गलत था, सही नाम कुणाल है।"],
            "query": "मेरा नाम क्या है?", "expected": "कुणाल", "expect_factstore": True,
        })
    # 5. Hinglish project name (10 cases)
    for i in range(10):
        cases.append({
            "id": f"ADV-HING-{i:02d}", "category": "hinglish_fact",
            "turns": [f"Mere project ka naam Vistara-{i} hai."],
            "query": "Mere project ka naam kya hai?", "expected": f"Vistara-{i}", "expect_factstore": True,
        })
    return cases


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, _ = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))
    model = ChakrGenesis38M(Genesis38MConfig(max_seq_len=512)).to(device)
    ckpt = torch.load(PKG_DIR / "chakr_38m_nr072_v020.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    model.eval()

    cases = build_60_adversarial_cases()
    mode_stats = {m: {"exact": 0, "wrong_slot": 0, "total_fact_queries": 0} for m in ("neural", "memory", "hybrid")}
    ambig_handled = 0

    for c in cases:
        for mode in ("neural", "memory", "hybrid"):
            mgr = ConversationManager(tok)
            for t in c["turns"]:
                mgr.add_turn("user", t)
            mgr.add_turn("user", c["query"])
            lbl, ans = answer_with_mode(mode, mgr, model, tok, c["query"], 0.0, device)
            if c["expect_factstore"]:
                mode_stats[mode]["total_fact_queries"] += 1
                if c["expected"].lower() in ans.lower():
                    mode_stats[mode]["exact"] += 1
            elif mode == "hybrid" and lbl == "[Neural Fallback]":
                ambig_handled += 1

    # Export/Import & Reset check
    mgr = ConversationManager(tok)
    mgr.add_turn("user", "My project code is ZXQ-999.")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "s.json"
        mgr.export_json(str(p))
        mgr2 = ConversationManager(tok)
        mgr2.import_json(str(p))
        assert len(mgr2.facts) == 1 and mgr2.facts[0]["value"] == "ZXQ-999"
        mgr2.reset()
        assert len(mgr2.facts) == 0

    out = {
        "mission": "NR-076",
        "total_adversarial_cases": len(cases),
        "mode_stats": mode_stats,
        "hybrid_ambiguous_and_prog_rejected": f"{ambig_handled}/20",
        "export_import_reset": "PASS",
    }
    (PROJECT_ROOT / "reports" / "nr076" / "NR076_EVAL_MATRIX.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"NR-076 Eval ({len(cases)} cases): Hybrid={mode_stats['hybrid']['exact']}/{mode_stats['hybrid']['total_fact_queries']}, Neural={mode_stats['neural']['exact']}/{mode_stats['neural']['total_fact_queries']}, Ambig/Prog Rejected={ambig_handled}/20")


if __name__ == "__main__":
    main()
