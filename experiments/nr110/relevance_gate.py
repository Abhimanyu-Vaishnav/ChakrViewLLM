"""NR-110 Isolated Experimental Relevance Gate & Masked Relevance Loss (No Production Edits)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ExperimentalRelevanceGate(nn.Module):
    """Per-source-token relevance gate: r_j = sigmoid(W_r [dec_h; enc_h_j])."""

    def __init__(self, hidden_size: int = 512):
        super().__init__()
        self.hidden_size = hidden_size
        self.proj = nn.Linear(hidden_size * 2, 1)

    def forward(
        self,
        dec_h: torch.Tensor,           # [B, H]
        enc_h: torch.Tensor,           # [B, S, H]
        copy_attn: torch.Tensor,       # [B, S]
        src_mask: torch.Tensor = None, # [B, S] bool
    ):
        B, S, H = enc_h.shape
        dec_exp = dec_h.unsqueeze(1).expand(B, S, H)
        rel_logits = self.proj(torch.cat([dec_exp, enc_h], dim=-1)).squeeze(-1)  # [B, S]
        rel_prob = torch.sigmoid(rel_logits)

        modulated = copy_attn * rel_prob
        if src_mask is not None:
            modulated = modulated * src_mask.to(modulated.dtype)

        denom = modulated.sum(dim=-1, keepdim=True)
        # Prevent NaN on all-masked rows
        safe_denom = denom.clamp(min=1e-9)
        norm_attn = modulated / safe_denom
        norm_attn = torch.where(denom > 0, norm_attn, torch.zeros_like(norm_attn))
        return rel_prob, norm_attn


def compute_relevance_loss(rel_prob: torch.Tensor, rel_targets: torch.Tensor):
    """Masked BCE loss: 1.0=RELEVANT_COPY, 0.0=SUPERSEDED/IRRELEVANT, -1.0=IGNORE."""
    valid = rel_targets >= 0.0
    if not valid.any():
        zero = torch.tensor(0.0, device=rel_prob.device, dtype=rel_prob.dtype, requires_grad=True)
        return zero, 0.0, 0.0

    p_valid = rel_prob[valid].clamp(1e-6, 1.0 - 1e-6)
    t_valid = rel_targets[valid].to(p_valid.dtype)
    bce = F.binary_cross_entropy(p_valid, t_valid)

    pos_mask = t_valid == 1.0
    neg_mask = t_valid == 0.0
    pos_loss = float(F.binary_cross_entropy(p_valid[pos_mask], t_valid[pos_mask]).item()) if pos_mask.any() else 0.0
    neg_loss = float(F.binary_cross_entropy(p_valid[neg_mask], t_valid[neg_mask]).item()) if neg_mask.any() else 0.0
    return bce, pos_loss, neg_loss
