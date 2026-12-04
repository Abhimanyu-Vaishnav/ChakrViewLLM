"""NR-107 Balanced Copy, Correction & Abstention Recovery Training (STAGE A: NO TRAINING)."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]


def compute_gate_bce_loss(p_gen: torch.Tensor, gate_targets: torch.Tensor) -> torch.Tensor:
    valid_mask = gate_targets >= 0.0
    if not valid_mask.any():
        return torch.tensor(0.0, device=p_gen.device, dtype=p_gen.dtype, requires_grad=True)
    p_valid = p_gen.squeeze(-1)[valid_mask].clamp(1e-6, 1.0 - 1e-6)
    t_valid = gate_targets[valid_mask].to(p_valid.dtype)
    return F.binary_cross_entropy(p_valid, t_valid)


def compute_superseded_pointer_loss(copy_attn: torch.Tensor, superseded_mask: torch.Tensor) -> torch.Tensor:
    """Penalize pointer attention mass placed on verified superseded identifier spans."""
    if not superseded_mask.any():
        return torch.tensor(0.0, device=copy_attn.device, dtype=copy_attn.dtype)
    sup_mass = (copy_attn * superseded_mask.to(copy_attn.dtype)).sum(dim=-1)
    return sup_mass.mean()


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
    parser.add_argument("--execute-authorized-training", action="store_true")
    args = parser.parse_args()

    cfg = json.loads((ROOT / "experiments" / "nr107" / "config.json").read_text(encoding="utf-8"))
    verify_parent_checkpoint(cfg)
    if not args.execute_authorized_training:
        print("NR107_STAGE_A_PREFLIGHT_OK — TRAINING_NOT_LAUNCHED")
        sys.exit(0)
    raise RuntimeError("Stage B training requires explicit user approval after Stage A.")


if __name__ == "__main__":
    main()
