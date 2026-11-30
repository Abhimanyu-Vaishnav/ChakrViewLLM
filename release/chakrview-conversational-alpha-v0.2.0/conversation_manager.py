"""NR-076 Phases 1-3: Structured FactStore, Multi-Entity Support & Slot Matching."""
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
        self.facts: List[Dict[str, object]] = []

    def add_turn(self, role: str, content: str):
        text = content.strip()
        turn_idx = len(self.turns)
        self.turns.append({"role": role, "content": text})
        if role == "user":
            self._extract_structured_facts(text, turn_idx)

    def _add_or_supersede(self, entity: str, slot: str, value: str, lang: str, turn_idx: int, is_correction: bool):
        value = value.rstrip(".,!?।")
        if value.lower() in ("hai", "hoon", "है", "हूँ", "kya", "what", "where", "the", "a"):
            return
        active_same = [f for f in self.facts if f["entity"] == entity and f["slot"] == slot and f["status"] == "active"]
        supersedes_id = None
        if active_same:
            if is_correction or entity == "user":
                for old in active_same:
                    old["status"] = "superseded"
                    supersedes_id = old["fact_id"]
        self.facts.append({
            "fact_id": f"F-{len(self.facts)+1:04d}",
            "entity": entity,
            "slot": slot,
            "value": value,
            "language": lang,
            "turn_idx": turn_idx,
            "status": "active",
            "supersedes": supersedes_id,
        })

    def _extract_structured_facts(self, text: str, turn_idx: int):
        is_corr = bool(re.search(r"(?:correction:|actually,|galat\s+tha|गलत\s+था|not\s+[A-Za-z0-9\-]+)", text, re.IGNORECASE))
        # Detect secondary project entity if mentioned
        ent_proj = "project_2" if re.search(r"(?:second\s+project|project\s+b|दूसरे\s+प्रोजेक्ट)", text, re.IGNORECASE) else "project_1"

        patterns = [
            (ent_proj, "project_code", "en", r"(?:project\s+code\s+is|project\s+b\s+code\s+is|code\s+is)\s+([A-Za-z0-9\-]+)"),
            (ent_proj, "project_code", "hi", r"(?:प्रोजेक्ट\s+कोड|प्रयोगशाला\s+का\s+कोड)\s+([A-Za-z0-9\-\u0900-\u097F]+)"),
            (ent_proj, "project_name", "en", r"(?:second\s+project\s+is\s+named|project\s+is\s+named|project\s+ka\s+naam)\s+([A-Za-z0-9\-\u0900-\u097F]+)"),
            (ent_proj, "project_name", "hi", r"(?:प्रोजेक्ट\s+का\s+नाम)\s+([A-Za-z0-9\-\u0900-\u097F]+)"),
            ("user", "location", "en", r"(?:live\s+in|moved\s+to)\s+([A-Za-z0-9\-\u0900-\u097F]+)"),
            ("user", "location", "hi", r"(?:मैं|Main)\s+([A-Za-z0-9\-\u0900-\u097F]+)\s+(?:में\s+रहता\s+हूँ|mein\s+rehta\s+hoon)"),
            ("user", "name", "en", r"(?:my\s+name\s+is|mera\s+naam)\s+([A-Za-z0-9\-\u0900-\u097F]+)"),
            ("user", "name", "hi", r"(?:मेरा\s+नाम|सही\s+नाम)\s+([A-Za-z0-9\-\u0900-\u097F]+)"),
        ]
        for ent, slot, lang, pat in patterns:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                self._add_or_supersede(ent, slot, m.group(1), lang, turn_idx, is_corr)

    def query_fact_store(self, query: str) -> Optional[str]:
        q = query.lower()
        # Reject programming code questions
        if any(w in q for w in ("python", "javascript", "c++", "sort a list", "function", "syntax", "algorithm")):
            return None

        slot = None
        if "project code" in q or "प्रोजेक्ट कोड" in query or "प्रयोगशाला का कोड" in query or ("code" in q and "my" in q):
            slot = "project_code"
        elif ("project" in q or "प्रोजेक्ट" in query) and ("naam" in q or "name" in q or "नाम" in query):
            slot = "project_name"
        elif "live" in q or "city" in q or "रहते" in query or "rehte" in q or "kahan" in q or "कहाँ" in query:
            slot = "location"
        elif "my name" in q or "mera naam" in q or "मेरा नाम" in query:
            slot = "name"

        if not slot:
            return None

        active = [f for f in self.facts if f["slot"] == slot and f["status"] == "active"]
        if not active:
            return None

        # Entity disambiguation for projects
        if slot in ("project_code", "project_name") and len(active) > 1:
            if re.search(r"(?:second|project\s+b|दूसरे)", q):
                matches = [f for f in active if f["entity"] == "project_2"]
                return str(matches[-1]["value"]) if matches else None
            if re.search(r"(?:first|project\s+a|पहले)", q):
                matches = [f for f in active if f["entity"] == "project_1"]
                return str(matches[-1]["value"]) if matches else None
            # Ambiguous when multiple projects exist and neither is specified
            return None

        return str(active[-1]["value"])

    def reset(self):
        self.conversation_id = str(uuid.uuid4())[:8]
        self.turns = []
        self.archived_summary = ""
        self.facts = []

    def export_json(self, path: str):
        data = {
            "conversation_id": self.conversation_id,
            "archived_summary": self.archived_summary,
            "facts": self.facts,
            "turns": self.turns,
        }
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def import_json(self, path: str):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.conversation_id = data.get("conversation_id", str(uuid.uuid4())[:8])
        self.archived_summary = data.get("archived_summary", "")
        self.facts = data.get("facts", [])
        self.turns = data.get("turns", [])

    def build_prompt_ids(self, include_summary: bool = True) -> List[int]:
        budget = self.max_context_tokens - self.reserve_gen_tokens
        kept = list(self.turns)
        dropped = []
        while len(kept) > 1:
            txt = self._format_turns(kept, self.archived_summary if include_summary else "")
            ids = [0] + self.tokenizer.encode(txt)
            if len(ids) <= budget:
                break
            dropped.append(kept.pop(0))
        if dropped and include_summary:
            facts = [t["content"][:80] for t in dropped if t["role"] == "user"]
            summary_piece = " | ".join(facts[-2:]) if facts else f"{len(dropped)} turn(s)"
            self.archived_summary = f"[Context Summary: {summary_piece}]"

        summary_ids = self.tokenizer.encode(f"System: {self.archived_summary}\n") if (include_summary and self.archived_summary) else []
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
        ids = self.build_prompt_ids(include_summary=True)
        return {
            "used_tokens": len(ids),
            "max_tokens": self.max_context_tokens,
            "turns": len(self.turns),
            "has_summary": bool(self.archived_summary),
            "active_facts": sum(1 for f in self.facts if f["status"] == "active"),
            "superseded_facts": sum(1 for f in self.facts if f["status"] == "superseded"),
        }
