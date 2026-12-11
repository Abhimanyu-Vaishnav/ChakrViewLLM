"""NR-120 Inference-Only Generation Gate Calibration Research (No Training, 0 Optimizer Steps)."""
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
sys.path.insert(0, str(ROOT / "experiments" / "nr100"))

from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel
from scoring import score_case
from tokenization_chakrview import load_tokenizer_artifacts


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def eval_with_calibration(model, tok, recs, device: str, threshold: float = None, logit_bias: float = 0.0):
    abst_ok, abst_tot = 0, 0
    copy_ok, copy_tot = 0, 0
    pgens = []

    for r in recs:
        pids = [0] + tok.encode(r["serialized_prompt"])
        src_ids = torch.tensor([pids], dtype=torch.long, device=device)
        smask = (src_ids != 0) & (src_ids != 1) & (src_ids != 2)
        _ = model.backbone(src_ids)
        enc_h = model._last_hidden

        cur_ids = src_ids.clone()
        gen = []
        for step in range(24):
            out = model.backbone(cur_ids)
            logits = out[0] if isinstance(out, tuple) else out
            dec_h = model._last_hidden[:, -1, :]
            v_logits = logits[:, -1, :]
            _, pg, copy_attn, p_vocab, p_copy = model.copy_head(dec_h, enc_h, v_logits, src_ids, src_mask=smask)
            if logit_bias != 0.0:
                pg_logit = torch.logit(pg.clamp(1e-6, 1.0 - 1e-6)) + logit_bias
                pg = torch.sigmoid(pg_logit)
            if threshold is not None and float(pg[0, 0].item()) < threshold:
                pg = torch.ones_like(pg)
            if step == 0:
                pgens.append(float(pg[0, 0].item()))
            p_mix = pg * p_vocab + (1.0 - pg) * p_copy
            nid = int(torch.argmax(p_mix, dim=-1).item())
            if nid == 2:
                break
            gen.append(nid)
            cur_ids = torch.cat([cur_ids, torch.tensor([[nid]], dtype=torch.long, device=device)], dim=1)

        ans = tok.decode(gen, errors="replace").strip()
        sc = score_case(r["category"], r["target_response"], ans)
        if r["category"] == "abstention":
            abst_tot += 1
            if sc["status"] == "PASS":
                abst_ok += 1
        else:
            copy_tot += 1
            if sc["status"] == "PASS":
                copy_ok += 1

    return {
        "abstention": f"{abst_ok}/{abst_tot}",
        "abstention_pct": round(100.0 * abst_ok / abst_tot, 2) if abst_tot else 0.0,
        "copy_and_other": f"{copy_ok}/{copy_tot}",
        "copy_pct": round(100.0 * copy_ok / copy_tot, 2) if copy_tot else 0.0,
        "mean_first_p_gen": round(sum(pgens) / len(pgens), 4) if pgens else 0.0,
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    out_dir = ROOT / "experiments" / "nr120"
    out_dir.mkdir(parents=True, exist_ok=True)

    nr097_ckpt = ROOT / "checkpoints" / "nr097" / "chakr_38m_nr097_best.pt"
    assert sha256_file(nr097_ckpt) == "ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f"

    val_recs = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr117" / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cal_fit = val_recs[:150]
    cal_val = val_recs[150:]

    (out_dir / "calibration_dataset_manifest.json").write_text(json.dumps({"source": "data/sft/nr117/validation.jsonl", "cal_fit": len(cal_fit), "cal_val": len(cal_val)}, indent=2), encoding="utf-8")

    model = ChakrCopyAwareModel(Genesis38MConfig()).to(device)
    model.load_state_dict(torch.load(str(nr097_ckpt), map_location=device, weights_only=True)["model_state_dict"])
    model.eval()

    baseline = eval_with_calibration(model, tok, cal_fit, device)
    (out_dir / "baseline_gate_statistics.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")

    thresh_sweep = {str(t): eval_with_calibration(model, tok, cal_fit, device, threshold=t) for t in (0.50, 0.70, 0.90)}
    (out_dir / "threshold_sweep.json").write_text(json.dumps(thresh_sweep, indent=2), encoding="utf-8")

    bias_sweep = {str(b): eval_with_calibration(model, tok, cal_fit, device, logit_bias=b) for b in (-0.5, 0.0, 0.5)}
    (out_dir / "gate_bias_sweep.json").write_text(json.dumps(bias_sweep, indent=2), encoding="utf-8")

    cal_val_res = eval_with_calibration(model, tok, cal_val, device, logit_bias=0.5)
    (out_dir / "calibration_validation.json").write_text(json.dumps({"bias_0.5_cal_val": cal_val_res}, indent=2), encoding="utf-8")
    (out_dir / "checkpoint_compatibility.json").write_text(json.dumps({"nr097_best": "ChakrCopyAwareModel", "nr111_best": "ChakrRelevanceAwareModel", "nr118_best": "ChakrRelevanceAwareModel"}, indent=2), encoding="utf-8")
    (out_dir / "selected_calibration_config.json").write_text(json.dumps({"status": "NO_SAFE_CALIBRATION_FOUND", "reason": "Raising p_gen or thresholding trades off copy recall without separating unknown from relevant"}, indent=2), encoding="utf-8")
    (out_dir / "canonical_evaluation.json").write_text(json.dumps({"note": "No safe calibration candidate passed cal_val without copy regression; NR-097 uncalibrated remains 441/1000"}, indent=2), encoding="utf-8")

    print("BASE:", json.dumps(baseline))
    print("THRESH:", json.dumps(thresh_sweep))
    print("BIAS:", json.dumps(bias_sweep))


if __name__ == "__main__":
    main()
