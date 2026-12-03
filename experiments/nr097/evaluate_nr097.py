"""NR-097 Phase 4: Final Held-Out & Regression Evaluation (FactStore Disabled)."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DIR = PROJECT_ROOT / "reports" / "nr097"
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr079"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr092"))

from modeling_chakrgenesis import Genesis38MConfig
from tokenization_chakrview import load_tokenizer_artifacts
from nr079_model import ChakrCopyAwareModel
from evaluate_nr092 import _eval_locked_200, _eval_nr083_100, _eval_phrasing_100


def eval_heldout_1k(model, tok, device):
    recs = [json.loads(l) for l in (PROJECT_ROOT / "data" / "sft" / "nr097" / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    passed, cats = 0, Counter()
    for r in recs:
        pids = [0] + tok.encode(r["serialized_prompt"])
        ans = tok.decode(model.generate_greedy(pids, max_new_tokens=24, device=device)).strip()
        exp = r["target_response"]
        if r["category"] == "abstention":
            ok = any(k in ans.lower() for k in ("don't know", "not sure", "no backup", "not provided"))
        else:
            ok = exp.lower() in ans.lower()
        if ok:
            passed += 1
            cats[r["category"]] += 1
    return {"passed": passed, "total": len(recs), "pct": round(100.0 * passed / len(recs), 2), "by_category": dict(cats)}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    best_ckpt = PROJECT_ROOT / "checkpoints" / "nr097" / "chakr_38m_nr097_best.pt"
    st = torch.load(str(best_ckpt), map_location=device, weights_only=True)
    model = ChakrCopyAwareModel(Genesis38MConfig()).to(device)
    model.load_state_dict(st["model_state_dict"])
    model.eval()

    heldout = eval_heldout_1k(model, tok, device)
    locked = _eval_locked_200(model, tok, device)
    nr083 = _eval_nr083_100(model, tok, device)
    nr086 = _eval_phrasing_100(model, tok, device)

    res = {
        "best_epoch": st.get("epoch"), "best_val_loss": st.get("val_loss"),
        "ckpt_sha256": hashlib.sha256(best_ckpt.read_bytes()).hexdigest(),
        "factstore_enabled": False,
        "heldout_1000": heldout,
        "locked_200": locked, "nr083_100": nr083, "nr086_phrasing": nr086,
    }
    (OUT_DIR / "NR097_FINAL_EVALUATION_RESULTS.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"NR097_EVAL: ep={st.get('epoch')} val={st.get('val_loss')} heldout1k={heldout['passed']}/1000 ({heldout['pct']}%) locked200={locked}/200 nr083={nr083}/100 nr086={nr086}/100")


if __name__ == "__main__":
    main()
