"""NR-077.4: Neural Recall Failure Investigation (Phases 1-6)."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
DATA_DIR = PROJECT_ROOT / "data" / "sft" / "nr077_1_1"
OUT_DIR = PROJECT_ROOT / "reports" / "nr077_4"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))

from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from chat_cli import answer_with_mode


def phase1_verify():
    ckpt_nr072 = PKG_DIR / "chakr_38m_nr072_v020.pt"
    tok_path = PKG_DIR / "vocab_4096" / "vocab.json"
    ckpt_nr077_3 = PROJECT_ROOT / "experiments" / "nr077_3" / "checkpoints" / "chakr_38m_nr077_3_best.pt"
    summary_077_3 = json.loads((PROJECT_ROOT / "reports" / "nr077_3" / "NR077_3_TRAINING_SUMMARY.json").read_text(encoding="utf-8"))

    h072 = hashlib.sha256(ckpt_nr072.read_bytes()).hexdigest()
    htok = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    h077_3 = hashlib.sha256(ckpt_nr077_3.read_bytes()).hexdigest()
    assert h072 == "805db0c176fb199413e0147c93302026580e7fe4cbe59230add6779f486f6c5b"
    assert htok == "db4d6119feddbcc08d0ca8c580965bfc2b6d9729aed741e83044181307e7218a"
    assert h077_3 == summary_077_3["best_checkpoint_sha256"]
    return {"nr072_sha256": h072, "tok_sha256": htok, "nr077_3_sha256": h077_3, "verified": True}


def phase2_tokenizer(tok):
    cases = [
        "PRJ-KAVACH-731", "Alice_11", "Bob_22", "अमित_529", "Jaipur_308",
        "My first project code is PRJ-KAVACH-731.",
        "मेरा नाम अमित_529 है।",
        "Mera shehar Jaipur_308 hai.",
        "X9_aB-7721_Z",
    ]
    res = []
    passed = 0
    for s in cases:
        ids = tok.encode(s)
        dec = tok.decode(ids)
        ok = (dec == s)
        if ok:
            passed += 1
        res.append({"input": s, "decoded": dec, "token_count": len(ids), "exact_match": ok})
    out = {"passed": passed, "total": len(cases), "cases": res}
    (OUT_DIR / "NR077_4_TOKENIZER_DIAGNOSTICS.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def phase3_prompt_flow(tok):
    mgr = ConversationManager(tok)
    mgr.add_turn("user", "My first project code is PRJ-KAVACH-731.", extract_facts=False)
    mgr.add_turn("user", "What is my first project code?", extract_facts=False)
    ids = mgr.build_prompt_ids(include_summary=False)
    dec = tok.decode(ids)
    out = {
        "prompt_token_count": len(ids),
        "max_context_tokens": mgr.max_context_tokens,
        "decoded_prompt": dec,
        "identifier_present_in_prompt": "PRJ-KAVACH-731" in dec,
        "special_token_0_prefix": ids[0] == 0,
    }
    (OUT_DIR / "NR077_4_PROMPT_FLOW_AUDIT.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def phase4_neural_comparison(tok, device):
    cfg = Genesis38MConfig()
    models = {}
    for name, path in [
        ("nr072", PKG_DIR / "chakr_38m_nr072_v020.pt"),
        ("nr077_3", PROJECT_ROOT / "experiments" / "nr077_3" / "checkpoints" / "chakr_38m_nr077_3_best.pt"),
    ]:
        m = ChakrGenesis38M(cfg).to(device)
        ckpt = torch.load(str(path), map_location=device, weights_only=True)
        m.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
        m.eval()
        models[name] = m

    mgr = ConversationManager(tok)
    mgr.add_turn("user", "My code is PRJ-KAVACH-731.", extract_facts=False)
    mgr.add_turn("user", "What is my code?", extract_facts=False)
    ids = mgr.build_prompt_ids(include_summary=False)
    x = torch.tensor([ids], dtype=torch.long, device=device)

    comp = {}
    for name, m in models.items():
        with torch.no_grad():
            out = m(x)
            logits = (out[0] if isinstance(out, tuple) else out)[0, -1, :]
            probs = F.softmax(logits, dim=-1)
            top_p, top_i = torch.topk(probs, 5)
            top_tokens = [{"token": tok.decode([int(i)]), "id": int(i), "prob": round(float(p), 4)} for p, i in zip(top_p, top_i)]
        _, gen = answer_with_mode("neural", mgr, m, tok, "What is my code?", 0.0, device)
        comp[name] = {"top5_next_tokens": top_tokens, "greedy_generation": gen}

    (OUT_DIR / "NR077_4_NEURAL_COMPARISON.json").write_text(json.dumps(comp, indent=2, ensure_ascii=False), encoding="utf-8")
    return comp


def phase5_dataset_coverage():
    train_recs = [json.loads(l) for l in (DATA_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cats = Counter(r.get("category", "unknown") for r in train_recs)
    langs = Counter(r.get("verified_language", r.get("language", "unknown")) for r in train_recs)
    # Check how many training records have underscored/hyphenated nonce identifiers
    nonce_copy = sum(1 for r in train_recs if "_" in r.get("target_response", "") or "-" in r.get("target_response", ""))
    cov = {
        "train_total": len(train_recs),
        "categories": dict(cats),
        "languages": dict(langs),
        "target_with_underscore_or_hyphen": nonce_copy,
        "nonce_copy_pct": round(100.0 * nonce_copy / max(1, len(train_recs)), 2),
    }
    (OUT_DIR / "NR077_4_DATASET_COVERAGE.json").write_text(json.dumps(cov, indent=2), encoding="utf-8")
    return cov


def phase6_eval_proposal():
    prop = {
        "status": "PROPOSED",
        "total_cases": 60,
        "categories": {
            "immediate_copy": 12,
            "delayed_recall": 12,
            "correction": 12,
            "multi_entity": 12,
            "abstention": 12,
        },
        "languages": ["en", "hi", "hinglish"],
        "factstore_disabled": True,
        "scoring": ["exact_match", "semantic_abstention"],
    }
    (OUT_DIR / "NR077_4_EVALUATION_PROPOSAL.json").write_text(json.dumps(prop, indent=2), encoding="utf-8")
    return prop


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    p1 = phase1_verify()
    p2 = phase2_tokenizer(tok)
    p3 = phase3_prompt_flow(tok)
    p4 = phase4_neural_comparison(tok, device)
    p5 = phase5_dataset_coverage()
    p6 = phase6_eval_proposal()
    print(f"P1={p1['verified']} P2={p2['passed']}/{p2['total']} P3_in_prompt={p3['identifier_present_in_prompt']} P5_nonce_pct={p5['nonce_copy_pct']}%")


if __name__ == "__main__":
    main()
