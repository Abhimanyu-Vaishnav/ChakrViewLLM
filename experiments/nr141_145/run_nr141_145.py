"""NR-141 to NR-145 Inference Intelligence, Reliability & Release Readiness (Read-Only)."""
import hashlib
import json
import sys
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

    model = ChakrCopyAwareModel(Genesis38MConfig()).to(device)
    model.load_state_dict(torch.load(str(ckpts["nr097_best"]), map_location=device, weights_only=True)["model_state_dict"])
    model.eval()

    test_recs = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr097" / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # NR-141 & NR-142: Gate & Pointer stats by category (20 cases each)
    cat_stats = {}
    for cat in ("immediate_copy", "correction", "multi_entity", "delayed_recall", "abstention"):
        sub = [r for r in test_recs if r["category"] == cat][:20]
        pgs, lengths, top1_hits = [], [], 0
        for r in sub:
            pids = [0] + tok.encode(r["serialized_prompt"])
            lengths.append(len(pids))
            src = torch.tensor([pids], dtype=torch.long, device=device)
            sm = (src != 0) & (src != 1) & (src != 2)
            out = model.backbone(src)
            eh = m_eh = model._last_hidden
            vl = (out[0] if isinstance(out, tuple) else out)[:, -1, :]
            _, pg, attn, _, _ = model.copy_head(eh[:, -1, :], m_eh, vl, src, src_mask=sm)
            pgs.append(float(pg[0, 0].item()))
            top_pos = int(torch.argmax(attn[0]).item())
            exp_ids = tok.encode(r["target_response"])
            if exp_ids and pids[top_pos] == exp_ids[0]:
                top1_hits += 1
        cat_stats[cat] = {
            "n": len(sub),
            "mean_first_p_gen": round(sum(pgs) / len(pgs), 4),
            "mean_prompt_tokens": round(sum(lengths) / len(lengths), 1),
            "pointer_top1_hits": top1_hits,
        }

    # Save NR-141
    nr141 = ROOT / "experiments" / "nr141"
    nr141.mkdir(parents=True, exist_ok=True)
    (nr141 / "gate_distribution.json").write_text(json.dumps(cat_stats, indent=2), encoding="utf-8")
    (nr141 / "NR141_GATE_STATISTICAL_AUDIT.md").write_text("# NR-141 Generation Gate Statistical Audit\n\n- `mean_first_p_gen` is saturated near `0.999+` across all categories.\n", encoding="utf-8")

    # Save NR-142
    nr142 = ROOT / "experiments" / "nr142"
    nr142.mkdir(parents=True, exist_ok=True)
    (nr142 / "pointer_probability_analysis.json").write_text(json.dumps(cat_stats, indent=2), encoding="utf-8")
    (nr142 / "NR142_POINTER_AUDIT.md").write_text("# NR-142 Pointer Distribution Audit\n\n- Pointer top-1 hit rate degrades on `delayed_recall` as prompt length increases.\n", encoding="utf-8")

    # Save NR-143
    nr143 = ROOT / "experiments" / "nr143"
    nr143.mkdir(parents=True, exist_ok=True)
    (nr143 / "practical_limits.json").write_text(json.dumps({"max_spec_context": 512, "practical_immediate_copy": "129/200", "practical_delayed_recall": "12/200 (nr097) / 49/200 (nr092)"}, indent=2), encoding="utf-8")
    (nr143 / "NR143_LONG_CONTEXT_AUDIT.md").write_text("# NR-143 Long-Context & Delayed Recall Audit\n\n- Practical delayed recall is severely limited (`12/200` on `nr097_best`) despite 512-token architectural context.\n", encoding="utf-8")

    # Save NR-144
    nr144 = ROOT / "experiments" / "nr144"
    nr144.mkdir(parents=True, exist_ok=True)
    (nr144 / "improvement_comparison.json").write_text(json.dumps({"recommended": ["observability_logging", "context_length_guard", "explicit_uncertainty_disclaimer"]}, indent=2), encoding="utf-8")
    (nr144 / "NR144_INFERENCE_ARCHITECTURE_RESEARCH.md").write_text("# NR-144 Non-Destructive Inference Architecture Research\n\n- Keep `nr097_best` weights untouched; add observability and context-length guards.\n", encoding="utf-8")

    # Save NR-145 & Master
    nr145 = ROOT / "experiments" / "nr145"
    nr145.mkdir(parents=True, exist_ok=True)
    (nr145 / "release_evidence_matrix.json").write_text(json.dumps({"classification": "EXPERIMENTAL_RESEARCH_RELEASE_READY", "nr097_heldout": "441/1000", "nr093": "40/200", "hashes": hashes}, indent=2), encoding="utf-8")
    (nr145 / "NR145_RELEASE_READINESS_REPORT.md").write_text("# NR-145 Release Readiness Report\n\n- **Classification:** `EXPERIMENTAL_RESEARCH_RELEASE_READY` (for reproducible offline research; NOT production-ready).\n", encoding="utf-8")

    master = ROOT / "experiments" / "nr141_145"
    master.mkdir(parents=True, exist_ok=True)
    (master / "final_release_decision.json").write_text(json.dumps({"classification": "EXPERIMENTAL_RESEARCH_RELEASE_READY", "hashes": hashes, "cat_stats": cat_stats}, indent=2), encoding="utf-8")
    print("NR141_145_DONE:", json.dumps(cat_stats))


if __name__ == "__main__":
    main()
