"""NR-081: Explicit Copy-Gate & Copy-Attention Supervision (Isolated Module).

Gate semantics (verified from pointer_copy_head.py):
  P_final(v) = p_gen * P_vocab(v) + (1 - p_gen) * sum_{j: src[j] == v} copy_attn(j)
  - p_gen = 1.0 -> pure vocabulary generation
  - p_gen = 0.0 -> pure pointer copying
"""
import torch
import torch.nn.functional as F


def compute_copy_gate_and_attention_loss(
    p_final: torch.Tensor,      # [B, T, V]
    p_gen: torch.Tensor,        # [B, T, 1]
    copy_attn: torch.Tensor,    # [B, T, S]
    labels: torch.Tensor,       # [B, T] (-100 for ignored/prompt/pad)
    src_ids: torch.Tensor,      # [B, S]
    src_mask: torch.Tensor,     # [B, S] bool (True = valid copyable source token)
    is_abstention: torch.Tensor = None,  # [B] bool (True = abstention example, exclude from copy=0)
    lambda_gate: float = 0.5,
    lambda_attn: float = 0.5,
    eos_id: int = 1,
    pad_id: int = 2,
):
    """Compute LM NLL loss + masked BCE gate loss + masked copy-attention loss."""
    shift_p = p_final[:, :-1, :]              # [B, T-1, V]
    shift_pg = p_gen[:, :-1, 0]               # [B, T-1]
    shift_attn = copy_attn[:, :-1, :]         # [B, T-1, S]
    shift_lbl = labels[:, 1:]                 # [B, T-1]

    valid_tgt = shift_lbl != -100             # [B, T-1]
    safe_lbl = shift_lbl.masked_fill(~valid_tgt, 0)

    # 1. Language model NLL loss
    tok_p = shift_p.gather(2, safe_lbl.unsqueeze(-1)).squeeze(-1)
    lm_loss = (-torch.log(tok_p.clamp(min=1e-9)) * valid_tgt.float()).sum() / valid_tgt.float().sum().clamp(min=1.0)

    # 2. Identify copyable target tokens (present in valid src_mask, not EOS/PAD, not abstention)
    # match_matrix: [B, T-1, S]
    match_matrix = (safe_lbl.unsqueeze(-1) == src_ids.unsqueeze(1)) & src_mask.unsqueeze(1)
    not_special = (safe_lbl != 0) & (safe_lbl != eos_id) & (safe_lbl != pad_id)
    has_src_match = match_matrix.any(dim=-1) & valid_tgt & not_special
    if is_abstention is not None:
        has_src_match = has_src_match & (~is_abstention.unsqueeze(1))

    # Gate loss: 0.0 for copyable tokens, 1.0 for non-copyable valid tokens
    gate_targets = (~has_src_match).float()
    pg_clamped = shift_pg.clamp(1e-6, 1.0 - 1e-6)
    bce = F.binary_cross_entropy(pg_clamped, gate_targets, reduction="none")
    gate_loss = (bce * valid_tgt.float()).sum() / valid_tgt.float().sum().clamp(min=1.0)

    # 3. Copy-attention loss over valid matching source positions (normalized multi-occurrence target)
    if has_src_match.any():
        match_f = match_matrix.float()
        target_dist = match_f / match_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        attn_prob_sum = (shift_attn * target_dist).sum(dim=-1)
        attn_loss = (-torch.log(attn_prob_sum.clamp(min=1e-9)) * has_src_match.float()).sum() / has_src_match.float().sum().clamp(min=1.0)
    else:
        attn_loss = shift_p.sum() * 0.0

    total_loss = lm_loss + lambda_gate * gate_loss + lambda_attn * attn_loss
    return total_loss, {
        "lm_loss": lm_loss,
        "gate_loss": gate_loss,
        "attention_loss": attn_loss,
        "copyable_tokens": int(has_src_match.sum().item()),
        "valid_tokens": int(valid_tgt.sum().item()),
    }
