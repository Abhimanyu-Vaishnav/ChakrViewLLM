"""NR-113 Isolated Experimental Relevance-Aware Inference Wrapper (Parity with train_nr111.py)."""
import sys
from pathlib import Path
from typing import List

import torch

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "nr079"))
sys.path.insert(0, str(ROOT / "experiments" / "nr110"))

from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel
from relevance_gate import ExperimentalRelevanceGate


class ChakrRelevanceAwareModel:
    """Executes ChakrCopyAwareModel + ExperimentalRelevanceGate with exact train_nr111.py parity."""

    def __init__(self, ckpt_path: Path, device: str = "cpu"):
        self.device = device
        self.model = ChakrCopyAwareModel(Genesis38MConfig()).to(device)
        self.rel_gate = ExperimentalRelevanceGate(hidden_size=512).to(device)

        st = torch.load(str(ckpt_path), map_location=device, weights_only=True)
        if "relevance_gate_state_dict" not in st:
            raise KeyError("Checkpoint missing required 'relevance_gate_state_dict'")
        self.model.load_state_dict(st["model_state_dict"], strict=True)
        self.rel_gate.load_state_dict(st["relevance_gate_state_dict"], strict=True)
        self.model.eval()
        self.rel_gate.eval()

    @torch.inference_mode()
    def step_probs(self, cur_ids: torch.Tensor, src_ids: torch.Tensor, enc_h: torch.Tensor, src_mask: torch.Tensor):
        out = self.model.backbone(cur_ids)
        logits = out[0] if isinstance(out, tuple) else out
        dec_h = self.model._last_hidden[:, -1, :]
        v_logits = logits[:, -1, :]

        _, p_gen, copy_attn, p_vocab, _ = self.model.copy_head(dec_h, enc_h, v_logits, src_ids, src_mask=src_mask)
        rel_prob, norm_attn = self.rel_gate(dec_h, enc_h, copy_attn, src_mask=src_mask)

        p_copy_rel = torch.zeros_like(p_vocab)
        p_copy_rel.scatter_add_(1, src_ids.clamp(0, p_vocab.shape[-1] - 1), norm_attn)
        p_mix = p_gen * p_vocab + (1.0 - p_gen) * p_copy_rel
        return p_mix, p_gen, rel_prob, norm_attn

    @torch.inference_mode()
    def generate_greedy(self, prompt_ids: List[int], max_new_tokens: int = 24, device: str = None) -> List[int]:
        dev = device or self.device
        src_ids = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        src_mask = (src_ids != 0) & (src_ids != 1) & (src_ids != 2)
        _ = self.model.backbone(src_ids)
        enc_h = self.model._last_hidden

        cur_ids = src_ids.clone()
        generated = []
        for _ in range(max_new_tokens):
            p_mix, _, _, _ = self.step_probs(cur_ids, src_ids, enc_h, src_mask)
            next_id = int(torch.argmax(p_mix, dim=-1).item())
            if next_id == 2:
                break
            generated.append(next_id)
            cur_ids = torch.cat([cur_ids, torch.tensor([[next_id]], dtype=torch.long, device=dev)], dim=1)
        return generated
