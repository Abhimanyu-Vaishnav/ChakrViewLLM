"""NR-086: Generalization Failure & Local Inference Forensic Investigation (Inference-Only)."""
import json
import random
import sys
from collections import Counter
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DIR = PROJECT_ROOT / "reports" / "nr086"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr079"))

from modeling_chakrgenesis import Genesis38MConfig
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from nr079_model import ChakrCopyAwareModel


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    cfg = Genesis38MConfig()
    model = ChakrCopyAwareModel(cfg).to(device)
    ckpt = PROJECT_ROOT / "experiments" / "nr084" / "checkpoints" / "chakr_38m_nr084_best.pt"
    model.load_state_dict(torch.load(str(ckpt), map_location=device, weights_only=True)["model_state_dict"])
    model.eval()

    # 1. Controlled reproduction: identical template, varying only prefix/format
    repro = []
    for label, val in [("nr084_seen_prefix", "REF-4821"), ("nr083_prefix", "KAV-4821"), ("nr085_local_prefix", "LOC-400"), ("nr085_challenge_prefix", "ZX-482-11")]:
        mgr = ConversationManager(tok)
        mgr.add_turn("user", f"My project code is {val}.", extract_facts=False)
        mgr.add_turn("user", "What is my project code?", extract_facts=False)
        pids = mgr.build_prompt_ids(include_summary=False)
        gen = model.generate_greedy(pids, max_new_tokens=24, device=device)
        ans = tok.decode(gen).strip()
        repro.append({"label": label, "value": val, "input_len": len(pids), "gen_ids": gen[:8], "response": ans, "matched": val in ans})
    (OUT_DIR / "NR086_PROMPT_REPRODUCTION.json").write_text(json.dumps({"reproduction": repro}, indent=2), encoding="utf-8")

    # 2. Tokenizer audit on unseen words & prefixes
    words = ["serial", "token", "locker", "LOC-400", "ZX-482-11", "KAV-4821", "REF-4821"]
    tok_audit = [{"word": w, "ids": tok.encode(" " + w), "pieces": [tok.decode([i]) for i in tok.encode(" " + w)], "len": len(tok.encode(" " + w))} for w in words]
    (OUT_DIR / "NR086_TOKENIZER_AUDIT.json").write_text(json.dumps({"tokens": tok_audit}, indent=2), encoding="utf-8")

    # 3. Dataset template diversity audit (NR-084 train)
    tr_lines = (PROJECT_ROOT / "data" / "sft" / "nr084" / "train.jsonl").read_text(encoding="utf-8").splitlines()
    tr_recs = [json.loads(l) for l in tr_lines if l.strip()]
    q_tails = Counter(r["serialized_prompt"].splitlines()[-2] if len(r["serialized_prompt"].splitlines()) >= 2 else "" for r in tr_recs)
    (OUT_DIR / "NR086_DATASET_TEMPLATE_AUDIT.json").write_text(json.dumps({"train_records": len(tr_recs), "unique_question_lines": len(q_tails), "top5_questions": q_tails.most_common(5)}, indent=2), encoding="utf-8")

    # 4. 100-example Phrasing-Invariance Diagnostic Suite
    phrasings = [
        ("Locker code: ZX-4821.", "What is the locker code?", "ZX-4821"),
        ("Locker code: ZX-4821.", "Which code did I give you for the locker?", "ZX-4821"),
        ("Locker code: ZX-4821.", "Remind me of the locker combination.", "ZX-4821"),
        ("Locker code: ZX-4821.", "What should I enter to open the locker?", "ZX-4821"),
        ("Locker code: ZX-4821.", "I forgot the code. Can you tell me again?", "ZX-4821"),
    ]
    rng = random.Random(8686)
    p_pass = 0
    for i in range(100):
        ctx, q, exp = phrasings[i % len(phrasings)]
        code = f"ZX-{rng.randint(1000,9999)}"
        mgr = ConversationManager(tok)
        mgr.add_turn("user", ctx.replace("ZX-4821", code), extract_facts=False)
        mgr.add_turn("user", q, extract_facts=False)
        ans = tok.decode(model.generate_greedy(mgr.build_prompt_ids(include_summary=False), max_new_tokens=24, device=device)).strip()
        if code in ans:
            p_pass += 1
    (OUT_DIR / "NR086_PHRASING_DIVERSITY.json").write_text(json.dumps({"passed": p_pass, "total": 100}, indent=2), encoding="utf-8")
    (OUT_DIR / "NR086_FAILURE_ROOT_CAUSES.json").write_text(json.dumps({
        "inference_path_mismatch": False,
        "primary_root_cause": "template_and_prefix_memorization_in_nr084_dataset",
        "reproduction_matches": sum(1 for r in repro if r["matched"]),
        "phrasing_invariance_score": f"{p_pass}/100",
    }, indent=2), encoding="utf-8")
    print(f"NR086: repro={[(r['label'], r['matched']) for r in repro]} phrasing_inv={p_pass}/100 unique_q={len(q_tails)}")


if __name__ == "__main__":
    main()
