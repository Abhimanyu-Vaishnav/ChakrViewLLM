"""NR-071 Phase D: Conversation Manager with Context-Window Accounting & Safe Truncation."""
import json
import uuid
from pathlib import Path
from typing import List, Dict


class ConversationManager:
    def __init__(self, tokenizer, max_context_tokens: int = 512, reserve_gen_tokens: int = 96):
        self.tokenizer = tokenizer
        self.max_context_tokens = max_context_tokens
        self.reserve_gen_tokens = reserve_gen_tokens
        self.conversation_id = str(uuid.uuid4())[:8]
        self.turns: List[Dict[str, str]] = []
        self.archived_summary: str = ""

    def add_turn(self, role: str, content: str):
        self.turns.append({"role": role, "content": content.strip()})

    def reset(self):
        self.conversation_id = str(uuid.uuid4())[:8]
        self.turns = []
        self.archived_summary = ""

    def export_json(self, path: str):
        data = {
            "conversation_id": self.conversation_id,
            "archived_summary": self.archived_summary,
            "turns": self.turns,
        }
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def build_prompt_ids(self) -> List[int]:
        budget = self.max_context_tokens - self.reserve_gen_tokens
        # Keep most recent turns within budget; if overflow, summarize dropped turns
        kept = list(self.turns)
        dropped = []
        while len(kept) > 1:
            txt = self._format_turns(kept)
            ids = [0] + self.tokenizer.encode(txt)
            if len(ids) <= budget:
                break
            dropped.append(kept.pop(0))
        if dropped and not self.archived_summary:
            self.archived_summary = f"[Earlier context: {len(dropped)} turn(s) archived]"
        txt = self._format_turns(kept)
        return ([0] + self.tokenizer.encode(txt))[-budget:]

    def _format_turns(self, turns: List[Dict[str, str]]) -> str:
        parts = []
        for t in turns:
            if t["role"] == "user":
                parts.append(f"User: {t['content']}\n")
            else:
                parts.append(f"Assistant: {t['content']}\n")
        parts.append("Assistant: ")
        return "".join(parts)

    def context_usage(self) -> Dict[str, int]:
        ids = self.build_prompt_ids()
        return {"used_tokens": len(ids), "max_tokens": self.max_context_tokens, "turns": len(self.turns)}
