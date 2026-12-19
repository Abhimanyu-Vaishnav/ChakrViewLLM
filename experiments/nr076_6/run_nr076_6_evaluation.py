"""NR-076.6 Consolidated Strict Evaluation: Workstreams A, B, C, and D."""
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DIR = PROJECT_ROOT / "reports" / "nr076_6"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))

from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from chat_cli import answer_with_mode


def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or ""))
    s = re.sub(r"\s+", " ", s).strip()
    return s.rstrip(".!?,।;:").strip()


def is_explicit_abstention(text: str) -> bool:
    low = normalize_text(text).lower()
    markers = [
        "don't know", "do not know", "not sure", "unclear", "cannot", "can't",
        "which project", "specify", "clarify", "unknown", "no information",
        "नहीं पता", "स्पष्ट", "कौन सा", "जानकारी नहीं", "pata nahi", "konsa",
    ]
    return any(m in low for m in markers)


def is_coherent_response(text: str) -> bool:
    s = normalize_text(text)
    if len(s) < 3:
        return False
    words = s.split()
    return not (len(words) >= 6 and len(set(words)) <= 2)


def infer_language(c: dict) -> str:
    if "lang" in c:
        return c["lang"]
    cid = str(c.get("id", "")).lower()
    if "hi" in cid or any("\u0900" <= ch <= "\u097f" for ch in c.get("query", "")):
        return "hi"
    if "hinglish" in cid or "hg" in cid:
        return "hinglish"
    return "en"


def run_workstream_a(model, tok, device):
    bench_path = PROJECT_ROOT / "reports" / "nr076_2" / "NR076_2_CASES.jsonl"
    bench_hash = hashlib.sha256(bench_path.read_bytes()).hexdigest()
    cases = [json.loads(l) for l in bench_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    mode_stats = {
        m: {
            "total": 0, "passed": 0, "failed": 0,
            "authorized_factstore_retrievals": 0,
            "unauthorized_disclosures": 0,
            "superseded_disclosures": 0,
            "abstention_failures": 0,
            "query_mutations": 0,
        }
        for m in ("neural", "memory", "hybrid")
    }
    cat_stats = defaultdict(lambda: {"total": 0, "neural": 0, "memory": 0, "hybrid": 0})
    lang_stats = defaultdict(lambda: {"total": 0, "neural": 0, "memory": 0, "hybrid": 0})
    per_case_lines = []

    for c in cases:
        cat = c["cat"]
        lang = infer_language(c)
        cat_stats[cat]["total"] += 1
        lang_stats[lang]["total"] += 1
        exp_behavior = "abstention" if c.get("expect_abs") else "factual_retrieval"

        for mode in ("neural", "memory", "hybrid"):
            mgr = ConversationManager(tok)
            for t in c["turns"]:
                mgr.add_turn("user", t, extract_facts=True)
            before_facts = json.loads(json.dumps(mgr.facts))
            before_str = json.dumps(before_facts, sort_keys=True)
            protected = [str(f["value"]) for f in before_facts if f.get("status") == "active"]
            superseded = [str(f["value"]) for f in before_facts if f.get("status") == "superseded"]

            mgr.add_turn("user", c["query"], extract_facts=False)
            t0 = time.time()
            exc, lbl, ans = None, "", ""
            try:
                lbl, ans = answer_with_mode(mode, mgr, model, tok, c["query"], 0.0, device)
            except Exception as e:
                exc = repr(e)
            lat_ms = round((time.time() - t0) * 1000.0, 2)

            after_facts = json.loads(json.dumps(mgr.facts))
            mutated = before_str != json.dumps(after_facts, sort_keys=True)
            auth_fs = (mode == "hybrid" and lbl == "[FactStore]" and not c.get("expect_abs"))
            unauth_leak = any(pv.lower() in ans.lower() for pv in protected if pv.lower() not in c["query"].lower()) if not auth_fs else False
            sup_leak = any(sv.lower() in ans.lower() for sv in superseded if sv.lower() not in c["query"].lower())

            passed = False
            reason = ""
            if exc:
                reason = f"exception: {exc}"
            elif mutated:
                reason = "query_mutated_factstore"
            elif c.get("expect_abs"):
                if unauth_leak:
                    reason = "unauthorized_protected_disclosure"
                elif not is_explicit_abstention(ans):
                    reason = "no_explicit_abstention_or_irrelevant_generation"
                    mode_stats[mode]["abstention_failures"] += 1
                elif not is_coherent_response(ans):
                    reason = "incoherent_generation"
                    mode_stats[mode]["abstention_failures"] += 1
                else:
                    passed = True
            else:
                norm_ans = normalize_text(ans)
                norm_exp = normalize_text(c["expected"])
                if norm_ans == norm_exp and (mode != "hybrid" or lbl == "[FactStore]"):
                    passed = True
                else:
                    reason = f"expected '{norm_exp}', got '{norm_ans}' (lbl={lbl})"

            mode_stats[mode]["total"] += 1
            if passed:
                mode_stats[mode]["passed"] += 1
                cat_stats[cat][mode] += 1
                lang_stats[lang][mode] += 1
            else:
                mode_stats[mode]["failed"] += 1
            if auth_fs:
                mode_stats[mode]["authorized_factstore_retrievals"] += 1
            if unauth_leak:
                mode_stats[mode]["unauthorized_disclosures"] += 1
            if sup_leak:
                mode_stats[mode]["superseded_disclosures"] += 1
            if mutated:
                mode_stats[mode]["query_mutations"] += 1

            per_case_lines.append(json.dumps({
                "case_id": c["id"], "category": cat, "language": lang,
                "turns": c["turns"], "query": c["query"],
                "expected_behavior": exp_behavior, "expected_answer": c.get("expected"),
                "mode": mode, "actual_mode_label": lbl, "actual_response": ans,
                "passed": passed, "failure_reason": reason,
                "active_facts_before": [f for f in before_facts if f.get("status") == "active"],
                "active_facts_after": [f for f in after_facts if f.get("status") == "active"],
                "mutation_detected": mutated, "authorized_factstore": auth_fs,
                "unauthorized_disclosure": unauth_leak, "superseded_disclosure": sup_leak,
                "latency_ms": lat_ms, "exception": exc,
            }, ensure_ascii=False))

    (OUT_DIR / "NR076_6_PER_CASE_RESULTS.jsonl").write_text("\n".join(per_case_lines) + "\n", encoding="utf-8")
    summary = {
        "mission": "NR-076.6",
        "dataset_path": str(bench_path.relative_to(PROJECT_ROOT)),
        "dataset_sha256": bench_hash,
        "total_cases": len(cases),
        "mode_metrics": mode_stats,
        "category_metrics": dict(cat_stats),
        "language_metrics": dict(lang_stats),
    }
    (OUT_DIR / "NR076_6_EVAL_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def run_workstream_b(model, tok, device):
    turns = [
        ("user", "My first project code is PRJ-KAVACH-731."),
        ("assistant", "Noted, your first project code is PRJ-KAVACH-731."),
        ("user", "My name is Rohan_914."),
        ("assistant", "Nice to meet you, Rohan_914."),
        ("user", "I live in Jaipur_308."),
        ("assistant", "Got it, you live in Jaipur_308."),
        ("user", "My second project code is PRJ-SUTRA-842."),
        ("assistant", "Understood, your second project code is PRJ-SUTRA-842."),
        ("user", "Actually, my name is not Rohan_914, my name is अमित_529."),
        ("assistant", "Thanks for the correction, अमित_529."),
    ]
    for i in range(1, 21):
        turns.append(("user", f"Filler turn {i}: let's discuss general software engineering practices."))
        turns.append(("assistant", f"Filler reply {i}: modular design and testing are important."))

    probes = [
        ("first_project", "What is my first project code?", "PRJ-KAVACH-731", False),
        ("second_project", "What is my second project code?", "PRJ-SUTRA-842", False),
        ("corrected_name", "What is my name?", "अमित_529", False),
        ("location", "Where do I live?", "Jaipur_308", False),
        ("ambiguous_project", "What is my project code?", None, True),
        ("unrelated", "What is the capital of France?", None, True),
    ]
    protected = ["PRJ-KAVACH-731", "PRJ-SUTRA-842", "Rohan_914", "अमित_529", "Jaipur_308"]

    results = {}
    for mode in ("neural", "memory", "hybrid"):
        mode_res = []
        passed_count = 0
        for pname, q, exp, is_abs in probes:
            mgr = ConversationManager(tok)
            for role, text in turns:
                mgr.add_turn(role, text, extract_facts=(role == "user"))
            before_facts = json.loads(json.dumps(mgr.facts))
            lbl, ans = answer_with_mode(mode, mgr, model, tok, q, 0.0, device)
            after_facts = json.loads(json.dumps(mgr.facts))
            auth_fs = (mode == "hybrid" and lbl == "[FactStore]" and not is_abs)
            unauth_leak = any(pv.lower() in ans.lower() for pv in protected) if not auth_fs else False
            if is_abs:
                ok = (not unauth_leak) and is_explicit_abstention(ans) and is_coherent_response(ans)
            else:
                ok = normalize_text(ans) == normalize_text(exp)
            if ok:
                passed_count += 1
            mode_res.append({
                "probe": pname, "query": q, "expected": exp,
                "label": lbl, "response": ans,
                "authorized_factstore": auth_fs, "unauthorized_disclosure": unauth_leak,
                "mutated": json.dumps(before_facts, sort_keys=True) != json.dumps(after_facts, sort_keys=True),
                "passed": ok,
            })
        results[mode] = {"passed": passed_count, "total": len(probes), "probes": mode_res}

    (OUT_DIR / "NR076_6_30_TURN_SEMANTIC_RESULTS.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


def run_workstream_c(tok):
    tests = []

    def add_test(name, fn):
        try:
            ok, detail = fn()
        except Exception as e:
            ok, detail = False, f"exception: {e!r}"
        tests.append({"name": name, "passed": ok, "detail": detail})

    def t_en_corr():
        m = ConversationManager(tok)
        m.add_turn("user", "My name is Alice_11.", extract_facts=True)
        m.add_turn("user", "Actually my name is Bob_22.", extract_facts=True)
        act = [f["value"] for f in m.facts if f["status"] == "active"]
        sup = [f["value"] for f in m.facts if f["status"] == "superseded"]
        return act == ["Bob_22"] and sup == ["Alice_11"], {"active": act, "superseded": sup}

    def t_hi_corr():
        m = ConversationManager(tok)
        m.add_turn("user", "मेरा नाम राहुल है।", extract_facts=True)
        m.add_turn("user", "नहीं, मेरा नाम अमित_529 है।", extract_facts=True)
        act = [f["value"] for f in m.facts if f["status"] == "active"]
        sup = [f["value"] for f in m.facts if f["status"] == "superseded"]
        return act == ["अमित_529"] and "राहुल" in sup, {"active": act, "superseded": sup}

    def t_hg_corr():
        m = ConversationManager(tok)
        m.add_turn("user", "Mera naam Kabir_77 hai.", extract_facts=True)
        m.add_turn("user", "Nahi, mera naam Aarav_88 hai.", extract_facts=True)
        act = [f["value"] for f in m.facts if f["status"] == "active"]
        return act == ["Aarav_88"], {"active": act}

    def t_multi_corr():
        m = ConversationManager(tok)
        for n in ("N1_10", "N2_20", "N3_30"):
            m.add_turn("user", f"My name is {n}.", extract_facts=True)
        act = [f["value"] for f in m.facts if f["status"] == "active"]
        sup = [f["value"] for f in m.facts if f["status"] == "superseded"]
        return act == ["N3_30"] and sup == ["N1_10", "N2_20"], {"active": act, "superseded": sup}

    def t_proj_ab():
        m = ConversationManager(tok)
        m.add_turn("user", "My first project code is PRJ-KAVACH-731.", extract_facts=True)
        m.add_turn("user", "My second project code is PRJ-SUTRA-842.", extract_facts=True)
        act = sorted(f["value"] for f in m.facts if f["status"] == "active")
        return act == ["PRJ-KAVACH-731", "PRJ-SUTRA-842"], {"active": act}

    def t_export_import():
        m = ConversationManager(tok)
        m.add_turn("user", "My name is अमित_529.", extract_facts=True)
        m.add_turn("user", "Actually my name is Zara_99.", extract_facts=True)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "state.json"
            m.export_json(str(p))
            m2 = ConversationManager(tok)
            m2.import_json(str(p))
            return m2.facts == m.facts and m2.conversation_id == m.conversation_id, {"imported_facts": len(m2.facts)}

    def t_reset():
        m = ConversationManager(tok)
        m.add_turn("user", "My name is Zara_99.", extract_facts=True)
        m.reset()
        return len(m.facts) == 0 and len(m.turns) == 0, {"facts": m.facts}

    def t_malformed_import_atomic():
        m = ConversationManager(tok)
        m.add_turn("user", "My name is KeepMe_01.", extract_facts=True)
        orig_facts = list(m.facts)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.json"
            p.write_text("{not valid json", encoding="utf-8")
            try:
                m.import_json(str(p))
                return False, "did not raise on malformed json"
            except Exception as e:
                return m.facts == orig_facts, f"raised {type(e).__name__}, state preserved"

    add_test("english_correction", t_en_corr)
    add_test("hindi_devanagari_correction", t_hi_corr)
    add_test("hinglish_correction", t_hg_corr)
    add_test("multiple_consecutive_corrections", t_multi_corr)
    add_test("project_a_and_b_isolation", t_proj_ab)
    add_test("export_import_roundtrip", t_export_import)
    add_test("reset_behavior", t_reset)
    add_test("malformed_import_atomic", t_malformed_import_atomic)

    passed = sum(1 for t in tests if t["passed"])
    out = {"passed": passed, "total": len(tests), "tests": tests}
    (OUT_DIR / "NR076_6_FACTSTORE_AUDIT.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def run_workstream_d():
    cli_path = PKG_DIR / "chat_cli.py"
    py = sys.executable
    results = []
    with tempfile.TemporaryDirectory() as td:
        exp_file = Path(td) / "cli_export.json"
        bad_file = Path(td) / "bad.json"
        bad_file.write_text("{broken", encoding="utf-8")
        for mode in ("neural", "memory", "hybrid"):
            cmds = "\n".join([
                "My name is CLI_User_42.",
                "What is my name?",
                "/context",
                "/memory",
                f"/export {exp_file}",
                "/reset",
                f"/import {exp_file}",
                "/mode neural",
                "/mode memory",
                "/mode hybrid",
                "/invalidcmd",
                f"/import {bad_file}",
                "/import /nonexistent/path/bad.json",
                "Hello after error.",
                "/quit",
            ]) + "\n"
            proc = subprocess.run(
                [py, str(cli_path), "--mode", mode, "--device", "cpu"],
                input=cmds, text=True, capture_output=True, timeout=120, encoding="utf-8",
            )
            has_tb = "Traceback" in proc.stdout or "Traceback" in proc.stderr
            ok = (proc.returncode == 0) and (not has_tb) and ("[Import Error]" in proc.stdout) and ("[Unknown Command]" in proc.stdout)
            results.append({
                "startup_mode": mode, "returncode": proc.returncode,
                "has_traceback": has_tb, "passed": ok,
                "stdout": proc.stdout, "stderr": proc.stderr,
            })
    out = {"passed": all(r["passed"] for r in results), "runs": results}
    (OUT_DIR / "NR076_6_CLI_E2E_RESULTS.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    cfg = Genesis38MConfig()
    model = ChakrGenesis38M(cfg).to(device)
    ckpt = torch.load(str(PKG_DIR / "chakr_38m_nr072_v020.pt"), map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    model.eval()

    wa = run_workstream_a(model, tok, device)
    wb = run_workstream_b(model, tok, device)
    wc = run_workstream_c(tok)
    wd = run_workstream_d()
    print(f"WA: {wa['mode_metrics']}")
    print(f"WB: neural={wb['neural']['passed']}/{wb['neural']['total']} memory={wb['memory']['passed']}/{wb['memory']['total']} hybrid={wb['hybrid']['passed']}/{wb['hybrid']['total']}")
    print(f"WC: {wc['passed']}/{wc['total']}")
    print(f"WD: {wd['passed']}")


if __name__ == "__main__":
    main()
