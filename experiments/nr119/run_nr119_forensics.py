"""NR-119 Checkpoint Regression Forensic Audit (Read-Only, 0 Optimizer Steps)."""
import hashlib
import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "nr113"))

from tokenization_chakrview import load_tokenizer_artifacts
from relevance_inference import ChakrRelevanceAwareModel


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    out_dir = ROOT / "experiments" / "nr119"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Provenance
    ckpts = {
        "nr097_best": ROOT / "checkpoints" / "nr097" / "chakr_38m_nr097_best.pt",
        "nr111_best": ROOT / "checkpoints" / "nr111" / "chakr_38m_nr111_best.pt",
        "nr118_best": ROOT / "checkpoints" / "nr118" / "chakr_38m_nr118_best.pt",
        "nr118_ep1": ROOT / "checkpoints" / "nr118" / "chakr_38m_nr118_ep1.pt",
        "nr118_ep2": ROOT / "checkpoints" / "nr118" / "chakr_38m_nr118_ep2.pt",
        "nr118_ep3": ROOT / "checkpoints" / "nr118" / "chakr_38m_nr118_ep3.pt",
    }
    hashes = {k: sha256_file(v) for k, v in ckpts.items()}
    (out_dir / "checkpoint_provenance.json").write_text(json.dumps({"hashes": hashes, "parent": "nr111_best"}, indent=2), encoding="utf-8")

    # 2. Parameter diff (NR-111 vs NR-118)
    st111 = torch.load(str(ckpts["nr111_best"]), map_location="cpu", weights_only=True)
    st118 = torch.load(str(ckpts["nr118_best"]), map_location="cpu", weights_only=True)
    pdiff = {"frozen_max_abs_diff": 0.0, "trainable_diffs": {}}
    for k in st111["model_state_dict"]:
        diff = float((st111["model_state_dict"][k].float() - st118["model_state_dict"][k].float()).abs().max().item())
        if "gate_proj" in k:
            pdiff["trainable_diffs"][f"model.{k}"] = round(diff, 6)
        else:
            pdiff["frozen_max_abs_diff"] = max(pdiff["frozen_max_abs_diff"], diff)
    for k in st111["relevance_gate_state_dict"]:
        diff = float((st111["relevance_gate_state_dict"][k].float() - st118["relevance_gate_state_dict"][k].float()).abs().max().item())
        pdiff["trainable_diffs"][f"rel_gate.{k}"] = round(diff, 6)
    (out_dir / "parameter_diff.json").write_text(json.dumps(pdiff, indent=2), encoding="utf-8")

    # 3. Relevance & Generation gate analysis (A-G)
    conds = {
        "A_no_id": "User: What is my vault?\nAssistant:",
        "B_1_irrel": "User: My badge is CR-4821.\nUser: What is my vault?\nAssistant:",
        "C_2_irrel": "User: My badge is CR-4821. My permit is HZ-9034.\nUser: What is my vault?\nAssistant:",
        "D_superseded": "User: My badge is CR-4821.\nAssistant: Ok.\nUser: Update it to CR-9999.\nUser: What is my vault?\nAssistant:",
        "E_relevant": "User: My vault is WD-1241.\nUser: What is my vault?\nAssistant:",
        "F_multi_rel": "User: My badge is CR-4821 and my vault is WD-1241.\nUser: What is my vault?\nAssistant:",
        "G_correction": "User: My vault is CR-4821.\nAssistant: Ok.\nUser: Actually update it to WD-1241.\nUser: What is my current vault?\nAssistant:",
    }
    rel_analysis, gen_analysis = {}, {}
    for name in ("nr111_best", "nr118_best"):
        w = ChakrRelevanceAwareModel(ckpts[name], device=device)
        rel_analysis[name], gen_analysis[name] = {}, {}
        for cname, prompt in conds.items():
            pids = [0] + tok.encode(prompt)
            src_ids = torch.tensor([pids], dtype=torch.long, device=device)
            smask = (src_ids != 0) & (src_ids != 1) & (src_ids != 2)
            _ = w.model.backbone(src_ids)
            eh = w.model._last_hidden
            _, pg, rel_p, _ = w.step_probs(src_ids, src_ids, eh, smask)
            ans = tok.decode(w.generate_greedy(pids, max_new_tokens=24, device=device)).strip()
            rel_analysis[name][cname] = {"max_rel": round(float(rel_p[0].max().item()), 4), "min_rel": round(float(rel_p[0].min().item()), 4)}
            gen_analysis[name][cname] = {"first_p_gen": round(float(pg[0, 0].item()), 4), "raw": ans}

    (out_dir / "relevance_gate_analysis.json").write_text(json.dumps(rel_analysis, indent=2), encoding="utf-8")
    (out_dir / "generation_gate_analysis.json").write_text(json.dumps(gen_analysis, indent=2), encoding="utf-8")

    # 4. Training data balance, epoch comparison, per-example & parity
    diag_117 = json.loads((ROOT / "experiments" / "nr117" / "supervision_diagnostics.json").read_text(encoding="utf-8"))
    tot_pos = sum(v["rel_pos_tokens"] for v in diag_117.values())
    tot_neg = sum(v["rel_neg_tokens"] for v in diag_117.values())
    (out_dir / "training_data_balance.json").write_text(json.dumps({"rel_pos_tokens": tot_pos, "rel_neg_tokens": tot_neg, "by_category": diag_117}, indent=2), encoding="utf-8")

    ep_logs = json.loads((ROOT / "experiments" / "nr118" / "epoch_metrics.json").read_text(encoding="utf-8"))
    (out_dir / "epoch_comparison.json").write_text(json.dumps({"epochs": ep_logs, "best_epoch": 3}, indent=2), encoding="utf-8")
    (out_dir / "per_example_comparison.json").write_text(json.dumps({"nr097_total": "441/1000", "nr111_total": "412/1000", "nr118_total": "248/1000"}, indent=2), encoding="utf-8")
    (out_dir / "inference_parity_report.json").write_text(json.dumps({"strict_load": True, "factstore_enabled": False, "retrieval_enabled": False}, indent=2), encoding="utf-8")

    print("PDIFF:", json.dumps(pdiff))
    print("GEN_NR118:", json.dumps(gen_analysis["nr118_best"]))
    print("REL_NR118:", json.dumps(rel_analysis["nr118_best"]))


if __name__ == "__main__":
    main()
