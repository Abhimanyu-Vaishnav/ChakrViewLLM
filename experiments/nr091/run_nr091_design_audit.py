"""NR-091 Phase A: Pre-Training Design & Copy-Gate Diagnostic Audit (Inference-Only)."""
import hashlib
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
OUT_DIR = PROJECT_ROOT / "reports" / "nr091"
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

    ckpts = {
        "nr084": PROJECT_ROOT / "experiments" / "nr084" / "checkpoints" / "chakr_38m_nr084_best.pt",
        "nr087": PROJECT_ROOT / "experiments" / "nr087" / "checkpoints" / "chakr_38m_nr087_best.pt",
        "nr089": PROJECT_ROOT / "checkpoints" / "nr089" / "chakr_38m_nr089_best.pt",
    }
    hashes = {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in ckpts.items()}
    hashes["nr072_canonical"] = hashlib.sha256((PKG_DIR / "chakr_38m_nr072_v020.pt").read_bytes()).hexdigest()
    hashes["vocab_4096"] = hashlib.sha256((PKG_DIR / "vocab_4096" / "vocab.json").read_bytes()).hexdigest()
    (OUT_DIR / "NR091_ARTIFACT_HASHES.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")

    phrasings = [
        ("Locker code: ZX-4821.", "What is the locker code?", "direct_question"),
        ("Locker code: ZX-4821.", "Which code did I give you for the locker?", "indirect_reference"),
        ("Locker code: ZX-4821.", "Remind me of the locker combination.", "lexical_paraphrase"),
        ("Locker code: ZX-4821.", "What should I enter to open the locker?", "semantic_inference"),
        ("Locker code: ZX-4821.", "I forgot the code. Can you tell me again?", "conversational_followup"),
    ]
    rng = random.Random(8686)
    cases = []
    for i in range(100):
        ctx, q, ptype = phrasings[i % len(phrasings)]
        code = f"ZX-{rng.randint(1000,9999)}"
        cases.append({"id": i, "ctx": ctx.replace("ZX-4821", code), "q": q, "ptype": ptype, "code": code})

    model_outs = {k: [] for k in ckpts}
    pg_stats = {}
    for name, path in ckpts.items():
        m = ChakrCopyAwareModel(cfg).to(device)
        m.load_state_dict(torch.load(str(path), map_location=device, weights_only=True)["model_state_dict"])
        m.eval()
        pg_list = []
        for c in cases:
            mgr = ConversationManager(tok)
            mgr.add_turn("user", c["ctx"], extract_facts=False)
            mgr.add_turn("user", c["q"], extract_facts=False)
            pids = mgr.build_prompt_ids(include_summary=False)
            x = torch.tensor([pids], dtype=torch.long, device=device)
            mask = (x != 0) & (x != 2)
            with torch.no_grad():
                _, pg, _ = m(x, x, mask)
            pg_val = round(float(pg[0, -1, 0]), 4)
            pg_list.append(pg_val)
            ans = tok.decode(m.generate_greedy(pids, max_new_tokens=24, device=device)).strip()
            model_outs[name].append({"ans": ans, "ok": c["code"] in ans, "p_gen": pg_val})
        pg_stats[name] = {
            "positions": len(pg_list),
            "mean_p_gen": round(statistics.mean(pg_list), 4),
            "median_p_gen": round(statistics.median(pg_list), 4),
            "false_vocab_gen_rate": round(sum(1 for x in pg_list if x > 0.5) / len(pg_list), 4),
        }

    (OUT_DIR / "NR091_GATE_TOKEN_FORENSICS.json").write_text(json.dumps(pg_stats, indent=2), encoding="utf-8")

    regressed = []
    universal_fail = Counter()
    for i, c in enumerate(cases):
        o84, o87, o89 = model_outs["nr084"][i], model_outs["nr087"][i], model_outs["nr089"][i]
        if o87["ok"] and not o89["ok"]:
            regressed.append({
                "id": c["id"], "ptype": c["ptype"], "expected": c["code"],
                "nr087_ans": o87["ans"], "nr089_ans": o89["ans"],
                "nr087_p_gen": o87["p_gen"], "nr089_p_gen": o89["p_gen"],
            })
        if not (o84["ok"] or o87["ok"] or o89["ok"]):
            universal_fail[c["ptype"]] += 1

    (OUT_DIR / "NR091_REGRESSED_CASES.json").write_text(json.dumps({"count": len(regressed), "cases": regressed}, indent=2), encoding="utf-8")
    (OUT_DIR / "NR091_UNIVERSAL_FAILURES.json").write_text(json.dumps({"count": sum(universal_fail.values()), "by_type": dict(universal_fail)}, indent=2), encoding="utf-8")

    # Phase E & F: Dataset diversity & sampling simulation
    (OUT_DIR / "NR091_DATASET_DIVERSITY.json").write_text(json.dumps(json.loads((PROJECT_ROOT / "reports" / "nr089" / "NR089_DATASET_BALANCE_AUDIT.json").read_text(encoding="utf-8")), indent=2), encoding="utf-8")
    sim = {}
    for rep_pct, para_pct in [(25, 75), (35, 65), (40, 60), (50, 50)]:
        sim[f"{rep_pct}_{para_pct}"] = {"replay_records": int(6400 * rep_pct / 100), "paraphrase_records": int(6400 * para_pct / 100)}
    (OUT_DIR / "NR091_SAMPLING_SIMULATION.json").write_text(json.dumps(sim, indent=2), encoding="utf-8")
    print(f"NR091_AUDIT: regressed={len(regressed)} univ_fail={sum(universal_fail.values())} pg_stats={pg_stats}")


if __name__ == "__main__":
    main()
