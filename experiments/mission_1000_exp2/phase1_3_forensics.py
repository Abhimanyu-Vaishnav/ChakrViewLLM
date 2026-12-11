"""Mission 1000 Phase II (Phases 1-3): Exp1 Forensic Analysis & Leakage Audit."""
import json
import sys
from collections import Counter
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DIR = PROJECT_ROOT / "reports" / "mission_1000_exp2"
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
    m = ChakrGenesis38M(cfg).to(device)
    st = torch.load(str(PROJECT_ROOT / "experiments" / "mission_1000" / "checkpoints" / "chakr_38m_m1000_exp1_best.pt"), map_location=device, weights_only=True)
    m.load_state_dict(st["model_state_dict"])
    m.eval()

    cases = build_200_cases()
    train_texts = set((PROJECT_ROOT / "data" / "sft" / "mission_1000" / "train.jsonl").read_text(encoding="utf-8").splitlines())
    bench_ids = {c["expected"] for c in cases if c["expected"]}
    id_overlap = sum(1 for bid in bench_ids if any(bid in line for line in train_texts))

    cat_pass = Counter()
    cat_tot = Counter()
    for c in cases:
        cat_tot[c["cat"]] += 1
        mgr = ConversationManager(tok)
        for t in c["turns"]:
            mgr.add_turn("user", t, extract_facts=False)
        mgr.add_turn("user", c["query"], extract_facts=False)
        _, ans = answer_with_mode("neural", mgr, m, tok, c["query"], 0.0, device)
        ok = (c["expected"].lower() in ans.lower()) if c["expected"] else any(k in ans.lower() for k in ("don't know", "not sure", "नहीं पता", "pata nahi", "not provided"))
        if ok:
            cat_pass[c["cat"]] += 1

    leak = {"benchmark_identifier_overlap_in_train": id_overlap, "leakage_free": id_overlap == 0}
    (OUT_DIR / "LEAKAGE_AUDIT.json").write_text(json.dumps(leak, indent=2), encoding="utf-8")

    md = ["# Exp1 Forensic Failure Analysis\n", f"- **Leakage Free:** `{leak['leakage_free']}` (`{id_overlap}` overlapping identifiers)\n", "## Category Breakdown\n"]
    for cat in sorted(cat_tot):
        md.append(f"- `{cat}`: `{cat_pass[cat]}/{cat_tot[cat]}`")
    (OUT_DIR / "EXP1_FAILURE_ANALYSIS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("P1_3:", dict(cat_pass), "leak_free=", leak["leakage_free"])


if __name__ == "__main__":
    main()
