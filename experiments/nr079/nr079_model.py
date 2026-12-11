"""NR-079: Isolated Copy-Aware ChakrView Model (ChakrGenesis38M + PointerCopyGateHead)."""
import sys
from pathlib import Path
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr078_copy_arch"))

from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from pointer_copy_head import PointerCopyGateHead


class ChakrCopyAwareModel(nn.Module):
    def __init__(self, cfg: Genesis38MConfig):
        super().__init__()
        self.backbone = ChakrGenesis38M(cfg)
        self.copy_head = PointerCopyGateHead(hidden_size=getattr(cfg, "n_embd", getattr(cfg, "d_model", 512)), vocab_size=cfg.vocab_size)
        self._last_hidden = None
        self.backbone.final_norm.register_forward_hook(self._hook_ln_f)

    def _hook_ln_f(self, module, inp, out):
        self._last_hidden = out

    def forward(self, input_ids: torch.Tensor, src_ids: torch.Tensor, src_mask: torch.Tensor):
        out = self.backbone(input_ids)
        logits = out[0] if isinstance(out, tuple) else out  # [B, T, V]
        hidden = self._last_hidden  # [B, T, H]
        B, T, H = hidden.shape
        S = src_ids.shape[1]

        # Encode source positions using backbone on src_ids
        with torch.no_grad():
            _ = self.backbone(src_ids)
            enc_hidden = self._last_hidden.detach()  # [B, S, H]

        # Compute copy-aware distribution for each decoding step t
        p_final, p_gen, copy_attn, _, _ = self.copy_head(
            hidden.reshape(B * T, H),
            enc_hidden.unsqueeze(1).expand(B, T, S, H).reshape(B * T, S, H),
            logits.reshape(B * T, -1),
            src_ids.unsqueeze(1).expand(B, T, S).reshape(B * T, S),
            src_mask.unsqueeze(1).expand(B, T, S).reshape(B * T, S),
        )
        return p_final.view(B, T, -1), p_gen.view(B, T, 1), copy_attn.view(B, T, S)

    @torch.no_grad()
    def generate_greedy(self, prompt_ids: list, max_new_tokens: int = 24, eos_id: int = 1, device: str = "cpu"):
        self.eval()
        src_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        src_mask = (src_ids != 0) & (src_ids != 2)
        _ = self.backbone(src_ids)
        enc_hidden = self._last_hidden.detach()

        cur = list(prompt_ids)
        gen = []
        for _ in range(max_new_tokens):
            x = torch.tensor([cur[-512:]], dtype=torch.long, device=device)
            out = self.backbone(x)
            logits = (out[0] if isinstance(out, tuple) else out)[:, -1, :]
            dec_h = self._last_hidden[:, -1, :]
            p_final, _, _, _, _ = self.copy_head(dec_h, enc_hidden, logits, src_ids, src_mask)
            nxt = int(p_final[0].argmax())
            if nxt == eos_id:
                break
            gen.append(nxt)
            cur.append(nxt)
        return gen
