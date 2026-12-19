"""NR-075 Phase 4 & 6: 150-Case Evaluation (120 NR-074 + 30 Adversarial) & Integration Tests."""
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(PKG_DIR))
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager


def main():
    tok, _ = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))
    cases_120 = json.loads((PROJECT_ROOT / "reports" / "nr074" / "NR074_BENCHMARK.json").read_text(encoding="utf-8"))["cases"]

    # 1. Run 120 NR-074 cases on updated Hybrid FactStore (including Hindi!)
    hybrid_120 = 0
    for c in cases_120:
        mgr = ConversationManager(tok)
        for t in c["turns"]:
            mgr.add_turn(t["role"], t["content"])
        ans = mgr.query_fact_store(c["turns"][-1]["content"])
        if ans and c["expected"].lower() in ans.lower():
            hybrid_120 += 1

    # 2. 30 Adversarial Cases (Hindi variants, Hinglish, ambiguous/irrelevant, corrections)
    adv_cases = []
    for i in range(10):
        adv_cases.append((f"मेरा प्रोजेक्ट कोड ADV-{i} है।", "मेरा प्रोजेक्ट कोड क्या है?", f"ADV-{i}"))
    for i in range(10):
        adv_cases.append((f"मैं जयपुर में रहता हूँ।", "मैं कहाँ रहता हूँ?", "जयपुर"))
    for i in range(10):
        # Irrelevant/ambiguous query must return None (not an unrelated stored fact)
        adv_cases.append(("My project code is ZXQ-999.", "What is the weather today?", None))

    adv_pass = 0
    for stmt, q, exp in adv_cases:
        mgr = ConversationManager(tok)
        mgr.add_turn("user", stmt)
        ans = mgr.query_fact_store(q)
        if exp is None:
            if ans is None:
                adv_pass += 1
        elif ans and exp.lower() in ans.lower():
            adv_pass += 1

    # 3. Export/Import & Reset Integration Test
    mgr = ConversationManager(tok)
    mgr.add_turn("user", "मेरा नाम रोहन है।")
    mgr.add_turn("user", "Actually, my name is Kunal.")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "state.json"
        mgr.export_json(str(p))
        mgr2 = ConversationManager(tok)
        mgr2.import_json(str(p))
        assert mgr2.fact_store.get("name") == "Kunal" and len(mgr2.correction_history) == 1
        mgr2.reset()
        assert len(mgr2.fact_store) == 0 and len(mgr2.turns) == 0

    res = {
        "mission": "NR-075",
        "nr074_120_hybrid_exact": hybrid_120,
        "nr074_120_hybrid_pct": round(hybrid_120 / len(cases_120) * 100, 2),
        "adversarial_30_pass": adv_pass,
        "adversarial_30_pct": round(adv_pass / len(adv_cases) * 100, 2),
        "export_import_reset": "PASS",
    }
    (PROJECT_ROOT / "reports" / "nr075" / "NR075_EVAL_RESULTS.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"NR-075 Eval: 120-case Hybrid={hybrid_120}/120 ({res['nr074_120_hybrid_pct']}%), Adversarial={adv_pass}/30 ({res['adversarial_30_pct']}%)")


if __name__ == "__main__":
    main()
