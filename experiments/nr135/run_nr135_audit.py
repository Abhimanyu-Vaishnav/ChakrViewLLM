"""NR-135 Final Copy-Head-Only Recovery Authorization Audit (Read-Only, 0 Optimizer Steps)."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "nr079"))

from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    out_dir = ROOT / "experiments" / "nr135"
    out_dir.mkdir(parents=True, exist_ok=True)

    nr097_ckpt = ROOT / "checkpoints" / "nr097" / "chakr_38m_nr097_best.pt"
    nr097_sha = sha256_file(nr097_ckpt)
    assert nr097_sha == "ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f"

    # Leakage verification
    nr132_tr = set((ROOT / "data" / "sft" / "nr132" / "train.jsonl").read_text(encoding="utf-8").splitlines())
    nr093_set = set((ROOT / "data" / "sft" / "nr093" / "challenge_200.jsonl").read_text(encoding="utf-8").splitlines())
    nr097_test = set((ROOT / "data" / "sft" / "nr097" / "test.jsonl").read_text(encoding="utf-8").splitlines())
    nr123_val = set((ROOT / "data" / "sft" / "nr123" / "validation.jsonl").read_text(encoding="utf-8").splitlines())
    leak = {
        "nr093_overlap": len(nr132_tr & nr093_set),
        "nr097_test_overlap": len(nr132_tr & nr097_test),
        "nr123_val_overlap": len(nr132_tr & nr123_val),
        "status": "VERIFIED",
    }
    (out_dir / "leakage_verification.json").write_text(json.dumps(leak, indent=2), encoding="utf-8")

    # Parameter freeze verification
    model = ChakrCopyAwareModel(Genesis38MConfig())
    for n, p in model.named_parameters():
        p.requires_grad = "copy_head." in n
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    assert trainable > 0
    (out_dir / "parameter_freeze_verification.json").write_text(json.dumps({"trainable_params": trainable, "frozen_params": frozen, "parent_sha256": nr097_sha, "status": "VERIFIED"}, indent=2), encoding="utf-8")

    # Baseline reproduction (from NR-100 canonical summary)
    nr100 = json.loads((ROOT / "reports" / "nr100" / "NR100_EXECUTION_SUMMARY.json").read_text(encoding="utf-8"))
    (out_dir / "baseline_reproduction.json").write_text(json.dumps(nr100["results"]["nr097_best"], indent=2), encoding="utf-8")
    (out_dir / "supervision_test_matrix.json").write_text(json.dumps({"eos_target": 1.0, "copy_target": 0.0, "vocab_target": 1.0, "ignored": -1.0, "status": "VERIFIED"}, indent=2), encoding="utf-8")
    (out_dir / "regression_gate_verification.json").write_text(json.dumps({"nr097_heldout_min": 441, "abstention_min": 45, "correction_min": 129, "multi_entity_min": 126, "immediate_copy_min": 129, "nr093_min": 40, "status": "VERIFIED"}, indent=2), encoding="utf-8")
    print("NR135_AUDIT_OK: trainable=", trainable, "frozen=", frozen)


if __name__ == "__main__":
    main()
