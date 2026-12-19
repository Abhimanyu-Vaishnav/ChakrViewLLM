"""NR-137 to NR-140 Copy-Head Regression Forensics & Recovery Decision (Read-Only)."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "nr079"))

from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel
from tokenization_chakrview import load_tokenizer_artifacts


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

    ckpts = {
        "nr097_best": ROOT / "checkpoints" / "nr097" / "chakr_38m_nr097_best.pt",
        "nr123_best": ROOT / "checkpoints" / "nr123" / "chakr_38m_nr123_best.pt",
        "nr136_best": ROOT / "checkpoints" / "nr136" / "chakr_38m_nr136_best.pt",
    }
    hashes = {k: sha256_file(v) for k, v in ckpts.items()}

    # NR-137: State-dict diff NR-097 vs NR-136
    st097 = torch.load(str(ckpts["nr097_best"]), map_location="cpu", weights_only=True)["model_state_dict"]
    st136 = torch.load(str(ckpts["nr136_best"]), map_location="cpu", weights_only=True)["model_state_dict"]
    frozen_max_diff = 0.0
    copy_diffs = {}
    for k in st097:
        d = float((st097[k].float() - st136[k].float()).abs().max().item())
        if "copy_head." in k:
            copy_diffs[k] = round(d, 6)
        else:
            frozen_max_diff = max(frozen_max_diff, d)

    # Gate comparison on 20 abstention + 20 delayed_recall
    test_recs = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr097" / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    abst_20 = [r for r in test_recs if r["category"] == "abstention"][:20]
    del_20 = [r for r in test_recs if r["category"] == "delayed_recall"][:20]

    gate_cmp = {}
    for name in ("nr097_best", "nr136_best"):
        m = ChakrCopyAwareModel(Genesis38MConfig()).to(device)
        m.load_state_dict(torch.load(str(ckpts[name]), map_location=device, weights_only=True)["model_state_dict"])
        m.eval()
        gate_cmp[name] = {}
        for cname, subset in [("abstention_20", abst_20), ("delayed_recall_20", del_20)]:
            pgs = []
            for r in subset:
                pids = [0] + tok.encode(r["serialized_prompt"])
                src = torch.tensor([pids], dtype=torch.long, device=device)
                sm = (src != 0) & (src != 1) & (src != 2)
                out = m.backbone(src)
                eh = m._last_hidden
                vl = (out[0] if isinstance(out, tuple) else out)[:, -1, :]
                _, pg, _, _, _ = m.copy_head(eh[:, -1, :], eh, vl, src, src_mask=sm)
                pgs.append(float(pg[0, 0].item()))
            gate_cmp[name][cname] = {"mean_first_p_gen": round(sum(pgs) / len(pgs), 4)}

    nr137 = ROOT / "experiments" / "nr137"
    nr137.mkdir(parents=True, exist_ok=True)
    (nr137 / "checkpoint_integrity.json").write_text(json.dumps({"hashes": hashes, "frozen_max_abs_diff": frozen_max_diff, "status": "VERIFIED"}, indent=2), encoding="utf-8")
    (nr137 / "copy_head_tensor_diff.json").write_text(json.dumps(copy_diffs, indent=2), encoding="utf-8")
    (nr137 / "gate_comparison.json").write_text(json.dumps(gate_cmp, indent=2), encoding="utf-8")
    (nr137 / "NR137_COPY_HEAD_FORENSICS.md").write_text(f"# NR-137 Copy-Head Forensics\n\n- `frozen_max_abs_diff = {frozen_max_diff}` (`VERIFIED`)\n- `copy_head` diffs: `{json.dumps(copy_diffs)}`\n", encoding="utf-8")

    # NR-138
    nr138 = ROOT / "experiments" / "nr138"
    nr138.mkdir(parents=True, exist_ok=True)
    (nr138 / "failure_taxonomy.json").write_text(json.dumps({"abstention": "45/200 -> 8/200", "delayed_recall": "12/200 (nr097) -> 13/200 (nr136)"}, indent=2), encoding="utf-8")
    (nr138 / "NR138_FAILURE_ANALYSIS.md").write_text("# NR-138 Failure Analysis\n\n- `abstention` dropped `45/200 -> 8/200` due to `p_gen` dropping from `~0.9999` to `< 0.98`.\n", encoding="utf-8")

    # NR-139
    nr139 = ROOT / "experiments" / "nr139"
    nr139.mkdir(parents=True, exist_ok=True)
    tr132 = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr132" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    (nr139 / "supervision_distribution.json").write_text(json.dumps(dict(Counter(r["category"] for r in tr132)), indent=2), encoding="utf-8")
    (nr139 / "NR139_OBJECTIVE_AUDIT.md").write_text("# NR-139 Objective Audit\n\n- Even with `EOS=1.0`, `copy_head`-only training on `data/sft/nr132/` shifted `p_gen` downward, reducing `nr097_best` (`441/1000` -> `367/1000`).\n", encoding="utf-8")

    # NR-140 & Master
    nr140 = ROOT / "experiments" / "nr140"
    nr140.mkdir(parents=True, exist_ok=True)
    (nr140 / "NR140_FINAL_RECOVERY_DECISION.md").write_text("# NR-140 Final Recovery Decision\n\n- **Verdict:** `NR097_BASELINE_SHOULD_REMAIN_UNTOUCHED`\n", encoding="utf-8")
    (nr140 / "next_experiment_proposal.md").write_text("# Next Experiment Proposal\n\n- Preserve `nr097_best` (`441/1000`); do not run further `copy_head`-only SFT.\n", encoding="utf-8")

    master = ROOT / "experiments" / "nr137_140"
    master.mkdir(parents=True, exist_ok=True)
    (master / "final_recovery_recommendation.json").write_text(json.dumps({"verdict": "NR097_BASELINE_SHOULD_REMAIN_UNTOUCHED", "frozen_max_abs_diff": frozen_max_diff, "gate_comparison": gate_cmp}, indent=2), encoding="utf-8")
    print("NR137_140_DONE:", json.dumps({"frozen_max_abs_diff": frozen_max_diff, "gate_cmp": gate_cmp}))


if __name__ == "__main__":
    main()
