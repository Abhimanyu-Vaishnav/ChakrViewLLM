"""NR-102 Controlled Copy-Gate Recovery Training Pipeline (PREPARED ONLY — DO NOT RUN WITHOUT AUTHORIZATION)."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]


def compute_gate_bce_loss(p_gen: torch.Tensor, gate_targets: torch.Tensor) -> torch.Tensor:
    """Compute BCE loss on valid gate_targets (0.0=copy, 1.0=vocab, -1.0=ignore)."""
    valid_mask = gate_targets >= 0.0
    if not valid_mask.any():
        return torch.tensor(0.0, device=p_gen.device, dtype=p_gen.dtype, requires_grad=True)
    p_valid = p_gen.squeeze(-1)[valid_mask].clamp(1e-6, 1.0 - 1e-6)
    t_valid = gate_targets[valid_mask].to(p_valid.dtype)
    return F.binary_cross_entropy(p_valid, t_valid)


def verify_parent_checkpoint(cfg: dict) -> str:
    ckpt_path = ROOT / cfg["parent_checkpoint"]
    h = hashlib.sha256()
    with ckpt_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != cfg["parent_sha256"]:
        raise RuntimeError(f"Parent checkpoint SHA-256 mismatch: expected {cfg['parent_sha256']}, got {actual}")
    return actual


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute-authorized-training", action="store_true", help="Must be explicitly passed when user authorizes training.")
    args = parser.parse_args()

    cfg = json.loads((ROOT / "experiments" / "nr102" / "config.json").read_text(encoding="utf-8"))
    verify_parent_checkpoint(cfg)

    if not args.execute_authorized_training:
        print("NR102_PREFLIGHT_OK — TRAINING_NOT_LAUNCHED (pass --execute-authorized-training only after explicit user authorization)")
        sys.exit(0)

    raise RuntimeError("Training is not authorized in NR-102 preparation phase.")


if __name__ == "__main__":
    main()
