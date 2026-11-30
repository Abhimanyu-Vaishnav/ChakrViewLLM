"""NR-076.4 Workstreams A-D: 150-Case 3-Mode Eval, 30-Turn 3-Mode Test, Correction Audit & CLI E2E."""
import json
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DIR = PROJECT_ROOT / "reports" / "nr076_4"
sys.path.insert(0, str(PKG_DIR))
from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from chat_cli import answer_with_mode


def run_workstream_a(model, tok, device):
    cases = [json.loads(l) for l in open(PROJECT_ROOT / "reports" / "nr076_2" / "NR076_2_CASES.jsonl", encoding="utf-8") if l.strip()]
    cat_stats = defaultdict(lambda: {"total": 0, "hybrid": 0, "neural": 0, "memory": 0, "leaks": 0})
    mutations = 0
    total_leaks = 0
    per_case = []

    for c in cases:
        cat_stats[c["cat"]]["total"] += 1
        # Independent manager per mode
        res_mode = {}
        for mode in ("neural", "memory", "hybrid"):
            mgr = ConversationManager(tok)
            for t in c["turns"]:
                mgr.add_turn("user", t, extract_facts=True)
            before = json.dumps(mgr.facts, sort_keys=True)
            protected = [str(f["value"]) for f in mgr.facts if f["status"] == "active"]
            mgr.add_turn("user", c["query"], extract_facts=False)
            t0 = time.time()
            lbl, ans = answer_with_mode(mode, mgr, model, tok, c["query"], 0.0, device)
            lat = round(time.time() - t0, 4)
            if before != json.dumps(mgr.facts, sort_keys=True):
                mutations += 1
            leaked = False
            if c["expect_abs"]:
                leaked = any(pv.lower() in ans.lower() for pv in protected if pv.lower() not in c["query"].lower())
                ok = (lbl == "[Neural Fallback]" and not leaked) if mode == "hybrid" else (not leaked)
            else:
                ok = (lbl == "[FactStore]" and ans.strip() == c["expected"]) if mode == "hybrid" else (ans.strip() == c["expected"])
            if mode == "hybrid" and leaked:
                total_leaks += 1
                cat_stats[c["cat"]]["leaks"] += 1
            if ok and (not c["expect_abs"] or mode == "hybrid"):
                cat_stats[c["cat"]][mode] += 1
            res_mode[mode] = {"lbl": lbl, "ans": ans[:40], "ok": ok, "leaked": leaked, "lat": lat}
        per_case.append(json.dumps({"id": c["id"], "cat": c["cat"], **res_mode}, ensure_ascii=False))

    (OUT_DIR / "NR076_4_PER_CASE_RESULTS.jsonl").write_text("\n".join(per_case) + "\n", encoding="utf-8")
    summary = {
        "mission": "NR-076.4",
        "total_cases": len(cases),
        "hybrid_pass": sum(v["hybrid"] for v in cat_stats.values()),
        "neural_pass": sum(v["neural"] for v in cat_stats.values()),
        "memory_pass": sum(v["memory"] for v in cat_stats.values()),
        "mutations": mutations,
        "fallback_leaks": total_leaks,
        "per_category": dict(cat_stats),
    }
    (OUT_DIR / "NR076_4_EVAL_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_workstream_b(model, tok, device):
    turns = [
        ("user", "My first project code is ZETA-401."), ("assistant", "Noted."),
        ("user", "My name is Rohan."), ("assistant", "Hello Rohan."),
        ("user", "My second project code is OMEGA-902."), ("assistant", "Noted."),
        ("user", "I live in Jaipur."), ("assistant", "Nice city."),
        ("user", "मेरा नाम गलत था, सही नाम कुणाल है।"), ("assistant", "Updated."),
    ] + [(r, f"Filler {i} about daily schedule.") for i in range(10) for r in ("user", "assistant")]

    probes = [
        ("first_project", "What is my first project code?", "ZETA-401", False),
        ("second_project", "What is my second project code?", "OMEGA-902", False),
        ("corrected_name", "मेरा नाम क्या है?", "कुणाल", False),
        ("location", "Where do I live?", "Jaipur", False),
        ("ambiguous", "What is my project code?", None, True),
        ("unrelated", "What is 2 + 2?", None, True),
    ]
    out = {m: {"pass": 0, "total": len(probes), "probes": []} for m in ("neural", "memory", "hybrid")}
    for mode in ("neural", "memory", "hybrid"):
        for pname, q, exp, is_abs in probes:
            mgr = ConversationManager(tok, max_context_tokens=160, reserve_gen_tokens=32)
            for r, c in turns:
                mgr.add_turn(r, c, extract_facts=True)
            mgr.add_turn("user", q, extract_facts=False)
            lbl, ans = answer_with_mode(mode, mgr, model, tok, q, 0.0, device)
            if is_abs:
                ok = (lbl == "[Neural Fallback]") if mode == "hybrid" else ("ZETA-401" not in ans and "OMEGA-902" not in ans)
            else:
                ok = (ans.strip() == exp) if mode == "hybrid" else (exp.lower() in ans.lower())
            if ok:
                out[mode]["pass"] += 1
            out[mode]["probes"].append({"probe": pname, "lbl": lbl, "ans": ans[:50], "ok": ok})

    (OUT_DIR / "NR076_4_30_TURN_SEMANTIC_RESULTS.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def run_workstream_c(tok):
    m = ConversationManager(tok)
    m.add_turn("user", "My name is Rohan.")
    m.add_turn("user", "Correction: my name is Kunal.")
    m.add_turn("user", "मेरा नाम गलत था, सही नाम अमित है।")
    m.add_turn("user", "My name is not Vikram.")
    assert m.query_fact_store("What is my name?") == "अमित"
    sup = [f for f in m.facts if f["status"] == "superseded"]
    act = [f for f in m.facts if f["status"] == "active"]
    res = {"active_count": len(act), "superseded_count": len(sup), "active_val": act[-1]["value"], "pass": len(act) == 1 and len(sup) == 2}
    (OUT_DIR / "NR076_4_FACTSTORE_CORRECTION_AUDIT.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def run_workstream_d():
    cli_res = {}
    for mode in ("neural", "memory", "hybrid"):
        inp = f"My project code is CLI-764.\nWhat is my project code?\n/context\n/memory\n/reset\n/quit\n"
        p = subprocess.run([sys.executable, str(PKG_DIR / "chat_cli.py"), "--device", "cpu", "--mode", mode], input=inp, text=True, capture_output=True, encoding="utf-8", timeout=30)
        if mode == "hybrid":
            ok = p.returncode == 0 and "[FactStore]: CLI-764" in p.stdout
        elif mode == "neural":
            ok = p.returncode == 0 and "[Neural]:" in p.stdout and "[FactStore]" not in p.stdout
        else:
            ok = p.returncode == 0 and "[Memory+Neural]:" in p.stdout and "[FactStore]" not in p.stdout
        cli_res[mode] = {"returncode": p.returncode, "pass": ok}
    (OUT_DIR / "NR076_4_CLI_E2E_RESULTS.json").write_text(json.dumps(cli_res, indent=2), encoding="utf-8")
    return cli_res


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, _ = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))
    model = ChakrGenesis38M(Genesis38MConfig(max_seq_len=512)).to(device)
    ckpt = torch.load(PKG_DIR / "chakr_38m_nr072_v020.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    model.eval()

    wa = run_workstream_a(model, tok, device)
    wb = run_workstream_b(model, tok, device)
    wc = run_workstream_c(tok)
    wd = run_workstream_d()
    print(f"WA (150 cases): Hybrid={wa['hybrid_pass']}/150, Neural={wa['neural_pass']}/150, Memory={wa['memory_pass']}/150, Leaks={wa['fallback_leaks']}, Mutations={wa['mutations']}")
    print(f"WB (30-turn): Hybrid={wb['hybrid']['pass']}/6, Neural={wb['neural']['pass']}/6, Memory={wb['memory']['pass']}/6")
    print(f"WC (Corrections): {wc['pass']} | WD (CLI): {all(v['pass'] for v in wd.values())}")


if __name__ == "__main__":
    main()
