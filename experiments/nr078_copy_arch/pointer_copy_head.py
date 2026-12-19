"""NR-078: Isolated Pointer-Generator / Copy-Gate Module for ChakrView (No canonical files modified)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PointerCopyGateHead(nn.Module):
    """Combines vocabulary generation distribution with source-position copy distribution.

    P_final(v) = p_gen * P_vocab(v) + (1 - p_gen) * sum_{j: src[j] == v} P_copy(j)
    """

    def __init__(self, hidden_size: int = 512, vocab_size: int = 4096):
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gate_proj = nn.Linear(hidden_size * 2, 1)

    def forward(
        self,
        dec_hidden: torch.Tensor,      # [B, H]
        enc_hidden: torch.Tensor,      # [B, S, H]
        vocab_logits: torch.Tensor,    # [B, V]
        src_ids: torch.Tensor,         # [B, S]
        src_mask: torch.Tensor = None, # [B, S] bool (True = valid, False = pad/special)
        force_p_gen: float = None,
    ):
        B, S, H = enc_hidden.shape
        q = self.q_proj(dec_hidden).unsqueeze(1)  # [B, 1, H]
        k = self.k_proj(enc_hidden)               # [B, S, H]
        attn_scores = torch.bmm(q, k.transpose(1, 2)).squeeze(1) / (H ** 0.5)  # [B, S]

        if src_mask is not None:
            attn_scores = attn_scores.masked_fill(~src_mask, float("-inf"))

        copy_attn = F.softmax(attn_scores, dim=-1)  # [B, S]
        context_vec = torch.bmm(copy_attn.unsqueeze(1), enc_hidden).squeeze(1)  # [B, H]

        if force_p_gen is not None:
            p_gen = torch.full((B, 1), float(force_p_gen), device=dec_hidden.device, dtype=dec_hidden.dtype)
        else:
            p_gen = torch.sigmoid(self.gate_proj(torch.cat([dec_hidden, context_vec], dim=-1)))  # [B, 1]

        p_vocab = F.softmax(vocab_logits, dim=-1)  # [B, V]
        p_copy = torch.zeros_like(p_vocab)
        p_copy.scatter_add_(1, src_ids.clamp(0, self.vocab_size - 1), copy_attn)

        p_final = p_gen * p_vocab + (1.0 - p_gen) * p_copy
        return p_final, p_gen, copy_attn, p_vocab, p_copy
