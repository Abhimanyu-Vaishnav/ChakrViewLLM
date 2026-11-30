"""NR-073 Part B: Deterministic ConversationManager with Protected Summary Budget."""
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

    def import_json(self, path: str):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.conversation_id = data.get("conversation_id", str(uuid.uuid4())[:8])
        self.archived_summary = data.get("archived_summary", "")
        self.turns = data.get("turns", [])

    def build_prompt_ids(self) -> List[int]:
        budget = self.max_context_tokens - self.reserve_gen_tokens
        kept = list(self.turns)
        dropped = []
        while len(kept) > 1:
            txt = self._format_turns(kept, self.archived_summary)
            ids = [0] + self.tokenizer.encode(txt)
            if len(ids) <= budget:
                break
            dropped.append(kept.pop(0))
        if dropped:
            facts = [t["content"][:80] for t in dropped if t["role"] == "user"]
            summary_piece = " | ".join(facts[-2:]) if facts else f"{len(dropped)} turn(s)"
            self.archived_summary = f"[Context Summary: {summary_piece}]"

        # Protect summary tokens first so summary is NEVER silently sliced away
        summary_ids = self.tokenizer.encode(f"System: {self.archived_summary}\n") if self.archived_summary else []
        recent_budget = max(16, budget - 1 - len(summary_ids))
        recent_txt = self._format_turns(kept, "")
        recent_ids = self.tokenizer.encode(recent_txt)[-recent_budget:]
        return [0] + summary_ids + recent_ids

    def _format_turns(self, turns: List[Dict[str, str]], summary: str = "") -> str:
        parts = []
        if summary:
            parts.append(f"System: {summary}\n")
        for t in turns:
            if t["role"] == "user":
                parts.append(f"User: {t['content']}\n")
            else:
                parts.append(f"Assistant: {t['content']}\n")
        parts.append("Assistant: ")
        return "".join(parts)

    def context_usage(self) -> Dict[str, object]:
        ids = self.build_prompt_ids()
        return {
            "used_tokens": len(ids),
            "max_tokens": self.max_context_tokens,
            "turns": len(self.turns),
            "has_summary": bool(self.archived_summary),
        }
