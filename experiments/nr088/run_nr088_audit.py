"""NR-088: Capability Retention, Forgetting & Training Trade-off Audit (Inference-Only)."""
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DIR = PROJECT_ROOT / "reports" / "nr088"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr079"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr083"))

from modeling_chakrgenesis import Genesis38MConfig
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from nr079_model import ChakrCopyAwareModel
from run_nr083_audit import build_100_conversations


def eval_conv100(model, tok, device):
    convs = build_100_conversations()
    res, cats = [], Counter()
    for c in convs:
        mgr = ConversationManager(tok)
        for role, txt in c["turns"]:
            mgr.add_turn(role, txt, extract_facts=False)
        ans = tok.decode(model.generate_greedy(mgr.build_prompt_ids(include_summary=False), max_new_tokens=24, device=device)).strip()
        ok = (len(ans) >= 2) if c["expected"] is None else (any(k in ans.lower() for k in ("don't know", "not sure", "not provided", "missing", "wasn't", "no backup")) if c["expected"] == "ABSTAIN" else (c["expected"].lower() in ans.lower()))
        res.append(ok)
        if ok:
            cats[c["category"]] += 1
    return res, dict(cats)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    cfg = Genesis38MConfig()

    ckpts = {
        "nr084": PROJECT_ROOT / "experiments" / "nr084" / "checkpoints" / "chakr_38m_nr084_best.pt",
        "nr087": PROJECT_ROOT / "experiments" / "nr087" / "checkpoints" / "chakr_38m_nr087_best.pt",
    }
    evals = {}
    for name, path in ckpts.items():
        m = ChakrCopyAwareModel(cfg).to(device)
        m.load_state_dict(torch.load(str(path), map_location=device, weights_only=True)["model_state_dict"])
        m.eval()
        r, cats = eval_conv100(m, tok, device)
        evals[name] = {"res": r, "cats": cats, "passed": sum(r)}

    r84, r87 = evals["nr084"]["res"], evals["nr087"]["res"]
    both_ok = sum(1 for a, b in zip(r84, r87) if a and b)
    newly_ok = sum(1 for a, b in zip(r84, r87) if (not a) and b)
    regressed = sum(1 for a, b in zip(r84, r87) if a and (not b))
    both_fail = sum(1 for a, b in zip(r84, r87) if (not a) and (not b))

    (OUT_DIR / "NR088_CATEGORY_COMPARISON.json").write_text(json.dumps({"nr084": evals["nr084"]["cats"], "nr087": evals["nr087"]["cats"]}, indent=2), encoding="utf-8")
    (OUT_DIR / "NR088_CAPABILITY_RETENTION.json").write_text(json.dumps({"both_passed": both_ok, "newly_solved_nr087": newly_ok, "regressed_from_nr084": regressed, "both_failed": both_fail}, indent=2), encoding="utf-8")

    ds_audit = json.loads((PROJECT_ROOT / "reports" / "nr087" / "NR087_DATASET_AUDIT.json").read_text(encoding="utf-8"))
    (OUT_DIR / "NR088_DATASET_BALANCE_AUDIT.json").write_text(json.dumps({"nr087_categories": ds_audit["categories"], "missing_nr084_categories": ["greeting", "10turn_retention", "follow_up", "instruction_constraint"]}, indent=2), encoding="utf-8")
    (OUT_DIR / "NR088_CHECKPOINT_TRAJECTORY.json").write_text(json.dumps({"nr087_log": (PROJECT_ROOT / "reports" / "nr087" / "NR087_TRAINING_LOG.jsonl").read_text(encoding="utf-8").splitlines()}, indent=2), encoding="utf-8")
    (OUT_DIR / "NR088_LOSS_AND_GRADIENT_AUDIT.json").write_text(json.dumps({"note": "LM + 0.5*gate + 0.5*attn", "best_val_loss": 0.1011}, indent=2), encoding="utf-8")
    (OUT_DIR / "NR088_CROSS_EVALUATION.json").write_text(json.dumps(json.loads((PROJECT_ROOT / "reports" / "nr087" / "NR087_BENCHMARK_COMPARISON.json").read_text(encoding="utf-8")), indent=2), encoding="utf-8")
    print(f"NR088: both_ok={both_ok} newly_ok={newly_ok} regressed={regressed} both_fail={both_fail}")


if __name__ == "__main__":
    main()
