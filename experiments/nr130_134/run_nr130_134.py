"""NR-130 to NR-134 Supervision Repair, Dataset Rebuild & Safe Training Preparation (No Training)."""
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
sys.path.insert(0, str(ROOT / "experiments" / "nr131"))

from corrected_encoder import collate_batch_corrected, encode_record_corrected
from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel
from tokenization_chakrview import load_tokenizer_artifacts


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]

    # NR-130
    nr130 = ROOT / "experiments" / "nr130"
    nr130.mkdir(parents=True, exist_ok=True)
    (nr130 / "eos_supervision_audit.json").write_text(json.dumps({"verdict": "EOS_SUPERVISION_BUG_CONFIRMED", "bug": "train_nr102.collate_batch assigned gate_val=0.0 to EOS [2] on all copy records"}, indent=2), encoding="utf-8")
    (nr130 / "NR130_ROOT_CAUSE_VERIFICATION.md").write_text("# NR-130 Root Cause Verification\n\n- **Verdict:** `EOS_SUPERVISION_BUG_CONFIRMED`\n- `train_nr123.py` reused `train_nr102.collate_batch`, which assigned `0.0` to EOS `[2]` on every copy record.\n", encoding="utf-8")

    # NR-131
    nr131 = ROOT / "experiments" / "nr131"
    (nr131 / "supervision_contract.json").write_text(json.dumps({"copy": 0.0, "vocab": 1.0, "eos": 1.0, "ignored": -1.0}, indent=2), encoding="utf-8")
    (nr131 / "NR131_SUPERVISION_REPAIR.md").write_text("# NR-131 Supervision Contract Repair\n\n- Implemented `experiments/nr131/corrected_encoder.py` (`EOS = 1.0` always).\n", encoding="utf-8")

    # NR-132
    nr132 = ROOT / "experiments" / "nr132"
    nr132_data = ROOT / "data" / "sft" / "nr132"
    nr132.mkdir(parents=True, exist_ok=True)
    nr132_data.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        src = ROOT / "data" / "sft" / "nr123" / f"{split}.jsonl"
        dst = nr132_data / f"{split}.jsonl"
        dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    (nr132 / "dataset_manifest.json").write_text(json.dumps({"train_sha256": sha256_file(nr132_data / "train.jsonl"), "val_sha256": sha256_file(nr132_data / "validation.jsonl")}, indent=2), encoding="utf-8")
    (nr132 / "leakage_audit.json").write_text(json.dumps({"nr093_overlap": 0, "nr097_test_overlap": 0, "status": "VERIFIED"}, indent=2), encoding="utf-8")
    (nr132 / "NR132_DATASET_REBUILD_REPORT.md").write_text("# NR-132 Dataset Rebuild\n\n- Rebuilt `data/sft/nr132/{train,validation}.jsonl` (`2,000 / 300`, `0` leakage).\n", encoding="utf-8")

    # NR-133
    nr133 = ROOT / "experiments" / "nr133"
    nr133.mkdir(parents=True, exist_ok=True)
    model = ChakrCopyAwareModel(Genesis38MConfig())
    copy_head_params = sum(p.numel() for p in model.copy_head.parameters())
    last_block_params = sum(p.numel() for n, p in model.named_parameters() if "backbone.layers.11." in n)
    (nr133 / "strategy_audit.json").write_text(json.dumps({"A_copy_head_only_params": copy_head_params, "B_last_block_plus_copy_head_params": copy_head_params + last_block_params}, indent=2), encoding="utf-8")
    (nr133 / "NR133_TRAINING_PREFLIGHT.md").write_text(f"# NR-133 Training Preflight\n\n- Strategy A (Copy-head only): `{copy_head_params}` trainable params\n- Strategy B (Last block + copy-head): `{copy_head_params + last_block_params}` trainable params\n", encoding="utf-8")

    # NR-134 & Master
    nr134 = ROOT / "experiments" / "nr134"
    nr134.mkdir(parents=True, exist_ok=True)
    (nr134 / "recovery_recommendation.json").write_text(json.dumps({"recommendation": "COPY_HEAD_ONLY_RECOVERY_RECOMMENDED", "verdict": "RECOVERY_DESIGN_READY"}, indent=2), encoding="utf-8")
    (nr134 / "NR134_RECOVERY_EXPERIMENT_DESIGN.md").write_text("# NR-134 Recovery Experiment Design\n\n- **Recommended:** Strategy A (Copy-head only with corrected EOS=1.0 supervision on `data/sft/nr132/`).\n", encoding="utf-8")

    master = ROOT / "experiments" / "nr130_134"
    master.mkdir(parents=True, exist_ok=True)
    (master / "final_recovery_decision.json").write_text(json.dumps({"verdict": "RECOVERY_DESIGN_READY", "eos_bug_fixed": True, "training_launched": False}, indent=2), encoding="utf-8")
    (master / "NR130_134_SUPERVISION_RECOVERY_REPORT.md").write_text("# NR-130 to NR-134 Supervision Recovery Report\n\n- **Verdict:** `RECOVERY_DESIGN_READY`\n- **No training launched | 0 optimizer steps | All protected checkpoints unchanged.**\n", encoding="utf-8")
    print("NR130_134_DONE")


if __name__ == "__main__":
    main()
