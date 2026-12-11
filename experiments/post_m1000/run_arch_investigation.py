"""Post-Mission 1000 Architecture Investigation (Phases 1, 2, 3, 5 - Inference-Only)."""
import json
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DIR = PROJECT_ROOT / "reports" / "post_m1000"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "mission_1000"))

from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from chat_cli import answer_with_mode
from run_final_benchmark import build_200_cases


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    cfg = Genesis38MConfig()
    model = ChakrGenesis38M(cfg).to(device)
    ckpt_path = PROJECT_ROOT / "experiments" / "mission_1000_exp3" / "checkpoints" / "chakr_38m_m1000_exp3_best.pt"
    model.load_state_dict(torch.load(str(ckpt_path), map_location=device, weights_only=True)["model_state_dict"])
    model.eval()

    # Phase 1: Find the exact Exp3 delayed_recall case that passed
    cases = [c for c in build_200_cases() if c["cat"] == "delayed_recall"]
    success_case = None
    for c in cases:
        mgr = ConversationManager(tok)
        for t in c["turns"]:
            mgr.add_turn("user", t, extract_facts=False)
        mgr.add_turn("user", c["query"], extract_facts=False)
        _, ans = answer_with_mode("neural", mgr, model, tok, c["query"], 0.0, device)
        if c["expected"].lower() in ans.lower():
            success_case = {"case": c, "generated": ans}
            break
    (OUT_DIR / "EXP3_SUCCESS_CASE_ANALYSIS.json").write_text(json.dumps(success_case or {}, indent=2, ensure_ascii=False), encoding="utf-8")

    # Phase 2: Teacher-forced vs Free-generation on unseen synthetic IDs
    diag_ids = ["Q9-7731", "Z4_8820", "MTR-91024", "xY7_kP2", "492817"]
    copy_res = []
    for did in diag_ids:
        mgr = ConversationManager(tok)
        mgr.add_turn("user", f"My code is {did}.", extract_facts=False)
        mgr.add_turn("user", "What is my code?", extract_facts=False)
        _, free_ans = answer_with_mode("neural", mgr, model, tok, "What is my code?", 0.0, device)

        p_ids = mgr.build_prompt_ids(include_summary=False)
        t_ids = tok.encode(" " + did)
        full = torch.tensor([p_ids + t_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(full)
            if isinstance(logits, tuple):
                logits = logits[0]
            tf_preds = [int(logits[0, len(p_ids) + k - 1].argmax()) for k in range(len(t_ids))]
        tf_acc = sum(1 for a, b in zip(tf_preds, t_ids) if a == b) / max(1, len(t_ids))
        copy_res.append({"id": did, "free_gen": free_ans, "free_match": did in free_ans, "teacher_forced_tok_acc": round(tf_acc, 4)})

    (OUT_DIR / "NEURAL_COPY_DIAGNOSTICS.json").write_text(json.dumps({"diagnostics": copy_res}, indent=2, ensure_ascii=False), encoding="utf-8")

    # Phase 5: Parameter count
    total_params = sum(p.numel() for p in model.parameters())
    print(f"SUCCESS_CASE={success_case['case']['id'] if success_case else None} | TF_ACC={[r['teacher_forced_tok_acc'] for r in copy_res]} | PARAMS={total_params}")


if __name__ == "__main__":
    main()
