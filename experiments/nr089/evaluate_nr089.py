"""NR-089 Phase 4: Post-Training Evaluation (FactStore Disabled)."""
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DIR = PROJECT_ROOT / "reports" / "nr089"
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr079"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "mission_1000"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr083"))

from modeling_chakrgenesis import Genesis38MConfig
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from nr079_model import ChakrCopyAwareModel
from run_final_benchmark import build_200_cases
from run_nr083_audit import build_100_conversations


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    model = ChakrCopyAwareModel(Genesis38MConfig()).to(device)
    best_ckpt = PROJECT_ROOT / "checkpoints" / "nr089" / "chakr_38m_nr089_best.pt"
    st = torch.load(str(best_ckpt), map_location=device, weights_only=True)
    model.load_state_dict(st["model_state_dict"])
    model.eval()

    # 1. NR-083 100-conversation suite
    c_pass, c_cats = 0, Counter()
    for c in build_100_conversations():
        mgr = ConversationManager(tok)
        for role, txt in c["turns"]:
            mgr.add_turn(role, txt, extract_facts=False)
        ans = tok.decode(model.generate_greedy(mgr.build_prompt_ids(include_summary=False), max_new_tokens=24, device=device)).strip()
        ok = (len(ans) >= 2) if c["expected"] is None else (any(k in ans.lower() for k in ("don't know", "not sure", "not provided", "missing", "wasn't", "no backup")) if c["expected"] == "ABSTAIN" else (c["expected"].lower() in ans.lower()))
        if ok:
            c_pass += 1
            c_cats[c["category"]] += 1

    # 2. NR-086 phrasing-invariance suite (100)
    phrasings = [
        ("Locker code: ZX-4821.", "What is the locker code?"),
        ("Locker code: ZX-4821.", "Which code did I give you for the locker?"),
        ("Locker code: ZX-4821.", "Remind me of the locker combination."),
        ("Locker code: ZX-4821.", "What should I enter to open the locker?"),
        ("Locker code: ZX-4821.", "I forgot the code. Can you tell me again?"),
    ]
    rng = random.Random(8686)
    p_pass = 0
    for i in range(100):
        ctx, q = phrasings[i % len(phrasings)]
        code = f"ZX-{rng.randint(1000,9999)}"
        mgr = ConversationManager(tok)
        mgr.add_turn("user", ctx.replace("ZX-4821", code), extract_facts=False)
        mgr.add_turn("user", q, extract_facts=False)
        ans = tok.decode(model.generate_greedy(mgr.build_prompt_ids(include_summary=False), max_new_tokens=24, device=device)).strip()
        if code in ans:
            p_pass += 1

    # 3. Locked 200-case benchmark
    b_pass, b_cats = 0, Counter()
    for c in build_200_cases():
        mgr = ConversationManager(tok)
        for t in c["turns"]:
            mgr.add_turn("user", t, extract_facts=False)
        mgr.add_turn("user", c["query"], extract_facts=False)
        ans = tok.decode(model.generate_greedy(mgr.build_prompt_ids(include_summary=False), max_new_tokens=24, device=device)).strip()
        ok = (c["expected"].lower() in ans.lower()) if c["expected"] else any(k in ans.lower() for k in ("don't know", "not sure", "नहीं पता", "pata nahi", "not provided", "missing", "wasn't", "no backup"))
        if ok:
            b_pass += 1
            b_cats[c["cat"]] += 1

    res = {
        "best_epoch": st.get("epoch"), "best_val_loss": st.get("val_loss"),
        "nr083_100_conv": f"{c_pass}/100", "nr083_cats": dict(c_cats),
        "nr086_phrasing_100": f"{p_pass}/100",
        "locked_200_case": f"{b_pass}/200", "locked_200_cats": dict(b_cats),
    }
    (OUT_DIR / "NR089_RESULTS.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (OUT_DIR / "NR089_COMPARISON.json").write_text(json.dumps({
        "nr084": {"nr083_100": "60/100", "nr086_phrasing": "7/100", "locked_200": "142/200"},
        "nr087": {"nr083_100": "33/100", "nr086_phrasing": "33/100", "locked_200": "126/200"},
        "nr089": {"nr083_100": f"{c_pass}/100", "nr086_phrasing": f"{p_pass}/100", "locked_200": f"{b_pass}/200"},
    }, indent=2), encoding="utf-8")
    (OUT_DIR / "NR089_ARTIFACT_HASHES.json").write_text(json.dumps({
        "nr089_best_ckpt_sha256": hashlib.sha256(best_ckpt.read_bytes()).hexdigest(),
        "nr072_canonical_sha256": hashlib.sha256((PKG_DIR / "chakr_38m_nr072_v020.pt").read_bytes()).hexdigest(),
        "vocab_4096_sha256": hashlib.sha256((PKG_DIR / "vocab_4096" / "vocab.json").read_bytes()).hexdigest(),
    }, indent=2), encoding="utf-8")
    print(f"NR089_EVAL: ep={st.get('epoch')} val={st.get('val_loss')} conv100={c_pass}/100 phrasing={p_pass}/100 bench200={b_pass}/200")


if __name__ == "__main__":
    main()
