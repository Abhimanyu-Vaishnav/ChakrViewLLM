"""NR-109 Relevance-Aware Copy Mechanism: Disposable Dry-Run Validation (0 Optimizer Steps)."""
import hashlib
import json
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ExperimentalRelevanceGate(nn.Module):
    """Disposable Option C prototype: per-source-token relevance r_j in (0, 1) modulating copy_attn."""

    def __init__(self, hidden_size: int = 512):
        super().__init__()
        self.proj = nn.Linear(hidden_size * 2, 1)

    def forward(self, dec_h: torch.Tensor, enc_h: torch.Tensor, copy_attn: torch.Tensor):
        B, S, H = enc_h.shape
        dec_exp = dec_h.unsqueeze(1).expand(B, S, H)
        rel_logits = self.proj(torch.cat([dec_exp, enc_h], dim=-1)).squeeze(-1)  # [B, S]
        rel_prob = torch.sigmoid(rel_logits)
        modulated_attn = copy_attn * rel_prob
        norm_attn = modulated_attn / modulated_attn.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        return rel_prob, norm_attn


def main():
    ckpts = {
        "nr097_best": ROOT / "checkpoints" / "nr097" / "chakr_38m_nr097_best.pt",
        "nr105_best": ROOT / "checkpoints" / "nr105" / "chakr_38m_nr105_best.pt",
        "nr107_best": ROOT / "checkpoints" / "nr107" / "chakr_38m_nr107_best.pt",
    }
    hashes = {k: sha256_file(v) for k, v in ckpts.items()}

    # Disposable dry-run shape & gradient check (NO optimizer step)
    proto = ExperimentalRelevanceGate(hidden_size=512)
    dec_h = torch.randn(2, 512)
    enc_h = torch.randn(2, 16, 512)
    copy_attn = F.softmax(torch.randn(2, 16), dim=-1)
    rel_targets = torch.randint(0, 2, (2, 16), dtype=torch.float32)

    rel_prob, norm_attn = proto(dec_h, enc_h, copy_attn)
    loss = F.binary_cross_entropy(rel_prob.clamp(1e-6, 1.0 - 1e-6), rel_targets)
    loss.backward()

    grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in proto.parameters())
    out = {
        "hashes": hashes,
        "dry_run": {
            "rel_prob_shape": list(rel_prob.shape),
            "norm_attn_shape": list(norm_attn.shape),
            "loss_finite": bool(torch.isfinite(loss).item()),
            "grad_finite": grad_ok,
            "trainable_params": sum(p.numel() for p in proto.parameters()),
            "optimizer_steps": 0,
        },
    }
    out_dir = ROOT / "experiments" / "nr109"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "NR109_FORENSICS.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
