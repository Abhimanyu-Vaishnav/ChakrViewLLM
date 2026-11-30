"""NR-075 Phase 2-3: ConversationManager with EN/HI/Hinglish Deterministic Fact Store."""
import json
import re
import uuid
from pathlib import Path
from typing import List, Dict, Optional


class ConversationManager:
    def __init__(self, tokenizer, max_context_tokens: int = 512, reserve_gen_tokens: int = 96):
        self.tokenizer = tokenizer
        self.max_context_tokens = max_context_tokens
        self.reserve_gen_tokens = reserve_gen_tokens
        self.conversation_id = str(uuid.uuid4())[:8]
        self.turns: List[Dict[str, str]] = []
        self.archived_summary: str = ""
        self.fact_store: Dict[str, str] = {}
        self.correction_history: List[Dict[str, str]] = []

    def add_turn(self, role: str, content: str):
        text = content.strip()
        turn_idx = len(self.turns)
        self.turns.append({"role": role, "content": text})
        if role == "user":
            self._extract_deterministic_facts(text, turn_idx)

    def _extract_deterministic_facts(self, text: str, turn_idx: int):
        # Support English, Hindi (Devanagari), and Hinglish without capturing trailing है/हूँ/hai/hoon
        patterns = [
            ("project_code", r"(?:project\s+code\s+is|प्रोजेक्ट\s+कोड|प्रयोगशाला\s+का\s+कोड|project\s+code)\s+([A-Za-z0-9\-\u0900-\u097F]+)"),
            ("project_name", r"(?:project\s+ka\s+naam|प्रोजेक्ट\s+का\s+नाम)\s+([A-Za-z0-9\-\u0900-\u097F]+)"),
            ("location", r"(?:live\s+in|moved\s+to)\s+([A-Za-z0-9\-\u0900-\u097F]+)"),
            ("location", r"(?:मैं|Main)\s+([A-Za-z0-9\-\u0900-\u097F]+)\s+(?:में\s+रहता\s+हूँ|mein\s+rehta\s+hoon)"),
            ("name", r"(?:my\s+name\s+is|mera\s+naam|मेरा\s+नाम)\s+([A-Za-z0-9\-\u0900-\u097F]+)"),
        ]
        for key, pat in patterns:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                val = m.group(1).rstrip(".,!?।")
                if val.lower() in ("hai", "hoon", "है", "हूँ", "kya", "what", "where"):
                    continue
                if key in self.fact_store and self.fact_store[key] != val:
                    self.correction_history.append({
                        "key": key, "old": self.fact_store[key], "new": val, "turn": turn_idx
                    })
                self.fact_store[key] = val

    def query_fact_store(self, query: str) -> Optional[str]:
        q = query.lower()
        if "code" in q or "कोड" in query:
            return self.fact_store.get("project_code")
        if ("project" in q or "प्रोजेक्ट" in query) and ("naam" in q or "name" in q or "नाम" in query):
            return self.fact_store.get("project_name")
        if "live" in q or "city" in q or "रहते" in query or "rehte" in q or "kahan" in q or "कहाँ" in query:
            return self.fact_store.get("location")
        if "name" in q or "naam" in q or "नाम" in query:
            return self.fact_store.get("name")
        return None

    def reset(self):
        self.conversation_id = str(uuid.uuid4())[:8]
        self.turns = []
        self.archived_summary = ""
        self.fact_store = {}
        self.correction_history = []

    def export_json(self, path: str):
        data = {
            "conversation_id": self.conversation_id,
            "archived_summary": self.archived_summary,
            "fact_store": self.fact_store,
            "correction_history": self.correction_history,
            "turns": self.turns,
        }
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def import_json(self, path: str):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.conversation_id = data.get("conversation_id", str(uuid.uuid4())[:8])
        self.archived_summary = data.get("archived_summary", "")
        self.fact_store = data.get("fact_store", {})
        self.correction_history = data.get("correction_history", [])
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
            parts.append(f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['content']}\n")
        parts.append("Assistant: ")
        return "".join(parts)

    def context_usage(self) -> Dict[str, object]:
        ids = self.build_prompt_ids()
        return {
            "used_tokens": len(ids),
            "max_tokens": self.max_context_tokens,
            "turns": len(self.turns),
            "has_summary": bool(self.archived_summary),
            "facts_tracked": len(self.fact_store),
        }
