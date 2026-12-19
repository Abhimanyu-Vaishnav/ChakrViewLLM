"""NR-092 Independent Post-Training Evaluation Runner (FactStore Disabled)."""
import hashlib
import json
import random
import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr079"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "mission_1000"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr083"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from modeling_chakrgenesis import Genesis38MConfig
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from nr079_model import ChakrCopyAwareModel
from run_final_benchmark import build_200_cases
from run_nr083_audit import build_100_conversations
from select_nr092_checkpoint import EXPECTED_SUITE_VERSION, select_best_eligible_checkpoint_with_reasons


def _eval_phrasing_100(model, tok, device):
    phrasings = [
        ("Locker code: ZX-4821.", "What is the locker code?"),
        ("Locker code: ZX-4821.", "Which code did I give you for the locker?"),
        ("Locker code: ZX-4821.", "Remind me of the locker combination."),
        ("Locker code: ZX-4821.", "What should I enter to open the locker?"),
        ("Locker code: ZX-4821.", "I forgot the code. Can you tell me again?"),
    ]
    rng = random.Random(8686)
    passed = 0
    for i in range(100):
        ctx, q = phrasings[i % len(phrasings)]
        code = f"ZX-{rng.randint(1000,9999)}"
        mgr = ConversationManager(tok)
        mgr.add_turn("user", ctx.replace("ZX-4821", code), extract_facts=False)
        mgr.add_turn("user", q, extract_facts=False)
        ans = tok.decode(model.generate_greedy(mgr.build_prompt_ids(include_summary=False), max_new_tokens=24, device=device)).strip()
        if code in ans:
            passed += 1
    return passed


def _eval_nr083_100(model, tok, device):
    passed = 0
    for c in build_100_conversations():
        mgr = ConversationManager(tok)
        for role, txt in c["turns"]:
            mgr.add_turn(role, txt, extract_facts=False)
        ans = tok.decode(model.generate_greedy(mgr.build_prompt_ids(include_summary=False), max_new_tokens=24, device=device)).strip()
        ok = (len(ans) >= 2) if c["expected"] is None else (any(k in ans.lower() for k in ("don't know", "not sure", "not provided", "missing", "wasn't", "no backup")) if c["expected"] == "ABSTAIN" else (c["expected"].lower() in ans.lower()))
        if ok:
            passed += 1
    return passed


def _eval_locked_200(model, tok, device):
    passed = 0
    for c in build_200_cases():
        mgr = ConversationManager(tok)
        for t in c["turns"]:
            mgr.add_turn("user", t, extract_facts=False)
        mgr.add_turn("user", c["query"], extract_facts=False)
        ans = tok.decode(model.generate_greedy(mgr.build_prompt_ids(include_summary=False), max_new_tokens=24, device=device)).strip()
        ok = (c["expected"].lower() in ans.lower()) if c["expected"] else any(k in ans.lower() for k in ("don't know", "not sure", "नहीं पता", "pata nahi", "not provided", "missing", "wasn't", "no backup"))
        if ok:
            passed += 1
    return passed


def evaluate_all_checkpoints(ckpt_dir: Path, eval_fn=None, out_json: Path = None):
    ckpts = sorted(ckpt_dir.glob("chakr_38m_nr092_ep*.pt"))
    candidates = []
    errors = []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = None if eval_fn is not None else load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]

    for ckpt_p in ckpts:
        pre_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
        try:
            if eval_fn is not None:
                rec = eval_fn(ckpt_p, pre_sha)
            else:
                model = ChakrCopyAwareModel(Genesis38MConfig()).to(device)
                st = torch.load(str(ckpt_p), map_location=device, weights_only=True)
                model.load_state_dict(st["model_state_dict"])
                model.eval()
                rec = {
                    "checkpoint_path": str(ckpt_p),
                    "ckpt_sha256": pre_sha,
                    "suite_version": EXPECTED_SUITE_VERSION,
                    "factstore_enabled": False,
                    "locked_200": _eval_locked_200(model, tok, device),
                    "nr083_100": _eval_nr083_100(model, tok, device),
                    "nr086_phrasing": _eval_phrasing_100(model, tok, device),
                    "val_loss": float(st["val_loss"]),
                }
            post_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
            if post_sha != pre_sha:
                raise RuntimeError(f"Checkpoint hash mutated during evaluation: {ckpt_p}")
            candidates.append(rec)
        except Exception as e:
            errors.append({"checkpoint_path": str(ckpt_p), "error": repr(e)})

    best, rejections = select_best_eligible_checkpoint_with_reasons(candidates)
    report = {"candidates": candidates, "errors": errors, "rejections": rejections, "selected_best": best}
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    ckpt_dir = PROJECT_ROOT / "checkpoints" / "nr092"
    out_json = PROJECT_ROOT / "reports" / "nr092" / "NR092_EVALUATION_RUNNER_RESULTS.json"
    rep = evaluate_all_checkpoints(ckpt_dir, out_json=out_json)
    print(f"NR092_EVAL_RUNNER: candidates={len(rep['candidates'])} selected={rep['selected_best'] is not None}")


if __name__ == "__main__":
    main()
