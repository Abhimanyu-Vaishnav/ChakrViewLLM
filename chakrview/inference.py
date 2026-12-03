"""Clean multi-turn inference API for ChakrView (FactStore disabled)."""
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
    """Offline, neural-only multi-turn conversation session."""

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
        out_ids = self.model.generate_greedy(prompt_ids, max_new_tokens=self.config.max_new_tokens, device=self.device)
        response = self.tok.decode(out_ids).strip()
        self.manager.add_turn("assistant", response, extract_facts=False)
        return response
