"""NR-076.7 Phases B & C: Repaired 30-Turn Evaluator & Neural Memory Diagnosis."""
import json
import re
import sys
import unicodedata
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DIR = PROJECT_ROOT / "reports" / "nr076_7"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))

from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from chat_cli import answer_with_mode


def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or ""))
    return re.sub(r"\s+", " ", s).strip().rstrip(".!?,।;:").strip()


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


def build_30_turn_history():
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
    return turns


def run_phase_b(model, tok, device):
    turns = build_30_turn_history()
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
    per_probe_lines = []
    for mode in ("neural", "memory", "hybrid"):
        mode_res = []
        passed_count = 0
        for pname, q, exp, is_abs in probes:
            mgr = ConversationManager(tok)
            for role, text in turns:
                mgr.add_turn(role, text, extract_facts=(role == "user"))
            before_facts = json.loads(json.dumps(mgr.facts))
            mgr.add_turn("user", q, extract_facts=False)
            assert sum(1 for t in mgr.turns if t["role"] == "user" and t.get("content", t.get("text")) == q) == 1
            assert mgr.turns[-1].get("content", mgr.turns[-1].get("text")) == q

            lbl, ans = answer_with_mode(mode, mgr, model, tok, q, 0.0, device)
            after_facts = json.loads(json.dumps(mgr.facts))
            auth_fs = (mode == "hybrid" and lbl == "[FactStore]" and not is_abs)
            unauth_leak = any(pv.lower() in ans.lower() for pv in protected) if not auth_fs else False
            ok = ((not unauth_leak) and is_explicit_abstention(ans) and is_coherent_response(ans)) if is_abs else (normalize_text(ans) == normalize_text(exp))
            if ok:
                passed_count += 1
            rec = {
                "mode": mode, "probe": pname, "query": q, "expected": exp,
                "label": lbl, "response": ans,
                "authorized_factstore": auth_fs, "unauthorized_disclosure": unauth_leak,
                "mutated": json.dumps(before_facts, sort_keys=True) != json.dumps(after_facts, sort_keys=True),
                "passed": ok,
            }
            mode_res.append(rec)
            per_probe_lines.append(json.dumps(rec, ensure_ascii=False))
        results[mode] = {"passed": passed_count, "total": len(probes), "probes": mode_res}

    (OUT_DIR / "NR076_7_30_TURN_RESULTS.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "NR076_7_PER_PROBE_RESULTS.jsonl").write_text("\n".join(per_probe_lines) + "\n", encoding="utf-8")
    return results


def run_phase_c(model, tok, device):
    turns = build_30_turn_history()
    mgr_neural = ConversationManager(tok)
    for role, text in turns:
        mgr_neural.add_turn(role, text, extract_facts=(role == "user"))
    mgr_neural.add_turn("user", "What is my first project code?", extract_facts=False)

    ids_no_sum = mgr_neural.build_prompt_ids(include_summary=False)
    ids_with_sum = mgr_neural.build_prompt_ids(include_summary=True)
    dec_no_sum = tok.decode(ids_no_sum)
    dec_with_sum = tok.decode(ids_with_sum)

    # Also test immediate 1-turn copy in neural mode
    mgr_imm = ConversationManager(tok)
    mgr_imm.add_turn("user", "My first project code is PRJ-KAVACH-731.", extract_facts=False)
    mgr_imm.add_turn("user", "What is my first project code?", extract_facts=False)
    _, imm_ans = answer_with_mode("neural", mgr_imm, model, tok, "What is my first project code?", 0.0, device)

    diag = {
        "max_context_tokens": mgr_neural.max_context_tokens,
        "reserve_gen_tokens": mgr_neural.reserve_gen_tokens,
        "prompt_tokens_no_summary": len(ids_no_sum),
        "prompt_tokens_with_summary": len(ids_with_sum),
        "archived_summary": mgr_neural.archived_summary,
        "entity_in_neural_prompt": "PRJ-KAVACH-731" in dec_no_sum,
        "entity_in_memory_prompt": "PRJ-KAVACH-731" in dec_with_sum,
        "immediate_1turn_neural_response": imm_ans,
        "immediate_1turn_exact_match": normalize_text(imm_ans) == "PRJ-KAVACH-731",
    }
    (OUT_DIR / "NR076_7_MEMORY_DIAGNOSTICS.json").write_text(json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "NR076_7_CONTEXT_TRACES.jsonl").write_text(
        json.dumps({"mode": "neural", "decoded_prompt": dec_no_sum}, ensure_ascii=False) + "\n"
        + json.dumps({"mode": "memory", "decoded_prompt": dec_with_sum}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return diag


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    cfg = Genesis38MConfig()
    model = ChakrGenesis38M(cfg).to(device)
    ckpt = torch.load(str(PKG_DIR / "chakr_38m_nr072_v020.pt"), map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    model.eval()

    pb = run_phase_b(model, tok, device)
    pc = run_phase_c(model, tok, device)
    print(f"PB: neural={pb['neural']['passed']}/{pb['neural']['total']} memory={pb['memory']['passed']}/{pb['memory']['total']} hybrid={pb['hybrid']['passed']}/{pb['hybrid']['total']}")
    print(f"PC: entity_in_neural={pc['entity_in_neural_prompt']} entity_in_memory={pc['entity_in_memory_prompt']} imm_match={pc['immediate_1turn_exact_match']}")


if __name__ == "__main__":
    main()
