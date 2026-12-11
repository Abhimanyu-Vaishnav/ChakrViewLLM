"""Clean multi-turn inference API for ChakrView (100% independent, offline)."""
import sys
from typing import Optional

import torch

from .config import InferenceConfig, ROOT
from .load_model import load_chakrview

PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

from conversation_manager import ConversationManager


class ChakrViewSession:
    """Offline, independent neural-only multi-turn conversation session."""

    def __init__(self, config: Optional[InferenceConfig] = None):
        self.config = config or InferenceConfig()
        self.model, self.tok, self.device = load_chakrview(self.config)
        self.manager = ConversationManager(self.tok)

    def reset(self) -> None:
        self.manager = ConversationManager(self.tok)

    @torch.inference_mode()
    def reply(self, user_message: str) -> str:
        msg = (user_message or "").strip()
        if not msg:
            return ""
        self.manager.add_turn("user", msg, extract_facts=False)
        prompt_ids = self.manager.build_prompt_ids(include_summary=False)
        x = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        out_ids = []
        for _ in range(self.config.max_new_tokens):
            out = self.model(x)
            logits = out[0] if isinstance(out, tuple) else out
            nid = int(logits[0, -1].argmax().item())
            if nid == 2:
                break
            out_ids.append(nid)
            x = torch.cat([x, torch.tensor([[nid]], dtype=torch.long, device=self.device)], dim=1)
        response = self.tok.decode(out_ids, errors="replace").strip()
        self.manager.add_turn("assistant", response, extract_facts=False)
        return response
