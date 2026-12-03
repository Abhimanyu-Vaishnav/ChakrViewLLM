"""NR-094: Deep Failure Forensic Investigation on 125 Failed NR-093 Cases (Inference-Only)."""
import hashlib
import json
import statistics
import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DIR = PROJECT_ROOT / "reports" / "nr094"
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

    target_cats = {"multiturn_memory", "followup", "exact_copy", "correction", "instruction"}
    cases = [json.loads(l) for l in (PROJECT_ROOT / "data" / "sft" / "nr093" / "challenge_200.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cases_125 = [c for c in cases if c["category"] in target_cats]
    assert len(cases_125) == 125

    ckpts = {
        "nr089_best": PROJECT_ROOT / "checkpoints" / "nr089" / "chakr_38m_nr089_best.pt",
        "nr092_ep3": PROJECT_ROOT / "checkpoints" / "nr092" / "chakr_38m_nr092_ep3.pt",
    }
    assert hashlib.sha256(ckpts["nr092_ep3"].read_bytes()).hexdigest() == "7aae1ca75e8f0e445d5ab309ec77efe14ca3b2e8f9ee1d7eb5fbefeb814aa763"

    models = {}
    for name, path in ckpts.items():
        m = ChakrCopyAwareModel(cfg).to(device)
        m.load_state_dict(torch.load(str(path), map_location=device, weights_only=True)["model_state_dict"])
        m.eval()
        models[name] = m

    records = []
    in_ctx_cnt = 0
    pg_89, pg_92 = [], []
    for c in cases_125:
        mgr = ConversationManager(tok)
        for role, txt in c["turns"]:
            mgr.add_turn(role, txt, extract_facts=False)
        pids = mgr.build_prompt_ids(include_summary=False)
        in_ctx = c["expected"] in tok.decode(pids)
        if in_ctx:
            in_ctx_cnt += 1

        x = torch.tensor([pids], dtype=torch.long, device=device)
        mask = (x != 0) & (x != 2)
        with torch.no_grad():
            _, p89, _ = models["nr089_best"](x, x, mask)
            _, p92, _ = models["nr092_ep3"](x, x, mask)
        v89, v92 = round(float(p89[0, -1, 0]), 4), round(float(p92[0, -1, 0]), 4)
        pg_89.append(v89)
        pg_92.append(v92)

        a89 = tok.decode(models["nr089_best"].generate_greedy(pids, max_new_tokens=24, device=device)).strip()
        a92 = tok.decode(models["nr092_ep3"].generate_greedy(pids, max_new_tokens=24, device=device)).strip()
        records.append({
            "id": c["id"], "category": c["category"], "expected": c["expected"],
            "in_context": in_ctx, "nr089_p_gen": v89, "nr092_p_gen": v92,
            "nr089_ans": a89, "nr092_ans": a92,
        })

    (OUT_DIR / "NR094_CASE_LEVEL_FAILURES.json").write_text(json.dumps({
        "total_cases": len(records),
        "in_context_count": in_ctx_cnt,
        "mean_p_gen_nr089": round(statistics.mean(pg_89), 4),
        "mean_p_gen_nr092": round(statistics.mean(pg_92), 4),
        "cases": records,
    }, indent=2), encoding="utf-8")
    print(f"NR094: cases={len(records)} in_ctx={in_ctx_cnt}/125 mean_pg89={round(statistics.mean(pg_89),4)} mean_pg92={round(statistics.mean(pg_92),4)}")


if __name__ == "__main__":
    main()
