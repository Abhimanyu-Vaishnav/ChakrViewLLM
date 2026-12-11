"""NR-076.1 Phases 1-3 & 6: Hardened ConversationManager with Query Isolation & Strict Budget."""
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

    def add_turn(self, role: str, content: str, extract_facts: bool = True):
        text = content.strip()
        turn_idx = len(self.turns)
        self.turns.append({"role": role, "content": text})
        if role == "user" and extract_facts and not self._is_question(text):
            self._extract_structured_facts(text, turn_idx)

    def _is_question(self, text: str) -> bool:
        low = text.lower().strip()
        if low.endswith("?") or low.endswith("।?"):
            return True
        return bool(re.match(r"^(what|where|who|which|how|when|kya|क्या|कहाँ)\b", low))

    def _add_or_supersede(self, entity_id: str, entity_type: str, attr: str, value: str, lang: str, turn_idx: int, is_corr: bool, prov: str):
        value = value.rstrip(".,!?।")
        if not value or value.lower() in ("hai", "hoon", "है", "हूँ", "kya", "what", "where", "क्या", "the", "a", "wrong", "गलत"):
            return
        active_same = [f for f in self.facts if f["entity_id"] == entity_id and f["attribute"] == attr and f["status"] == "active"]
        supersedes_id = None
        if active_same and (is_corr or entity_id == "user"):
            for old in active_same:
                old["status"] = "superseded"
                supersedes_id = old["fact_id"]
        self.facts.append({
            "fact_id": f"F-{len(self.facts)+1:04d}",
            "entity_id": entity_id,
            "entity_type": entity_type,
            "attribute": attr,
            "value": value,
            "language": lang,
            "source_turn": turn_idx,
            "status": "active",
            "confidence": 1.0,
            "supersedes": supersedes_id,
            "provenance": prov[:80],
        })

    def _extract_structured_facts(self, text: str, turn_idx: int):
        # Skip pure negative statements without correction
        is_corr = bool(re.search(r"(?:correction|actually|galat\s+tha|गलत\s+था|सही\s+नाम|correct\s+name|moved\s+to|bola\s+tha|nahi\s*,\s*mera\s+naam|नहीं\s*,\s*मेरा\s+नाम|not\s+\S+\s*,\s*my\s+name)", text, re.IGNORECASE))
        if re.search(r"\b(not|never|nahi|नहीं)\b", text, re.IGNORECASE) and not is_corr:
            return

        ent_proj = "project_2" if re.search(r"(?:second\s+project|project\s+b|doosre\s+project|दूसरे\s+प्रोजेक्ट)", text, re.IGNORECASE) else "project_1"

        patterns = [
            (ent_proj, "project", "project_code", "en", r"(?:project\s+code\s+is|project\s+b\s+code\s+is|code\s+is)\s+([A-Za-z0-9_\-]+)"),
            (ent_proj, "project", "project_code", "hi", r"(?:प्रोजेक्ट\s+कोड|प्रयोगशाला\s+का\s+कोड)\s+([A-Za-z0-9_\-\u0900-\u097F]+)"),
            (ent_proj, "project", "project_name", "en", r"(?:second\s+project\s+is\s+named|project\s+is\s+named|project\s+ka\s+naam)\s+([A-Za-z0-9_\-\u0900-\u097F]+)"),
            (ent_proj, "project", "project_name", "hi", r"(?:प्रोजेक्ट\s+का\s+नाम)\s+([A-Za-z0-9_\-\u0900-\u097F]+)"),
            ("user", "person", "location", "en", r"(?:live\s+in|moved\s+to)\s+([A-Za-z0-9_\-\u0900-\u097F]+)"),
            ("user", "person", "location", "hi", r"(?:मैं|Main)\s+([A-Za-z0-9_\-\u0900-\u097F]+)\s+(?:में\s+रहता\s+हूँ|mein\s+rehta\s+hoon)"),
            ("user", "person", "name", "en", r"(?:my\s+name\s+is|correct\s+name\s+is|mera\s+naam|sahi\s+naam)\s+([A-Za-z0-9_\-\u0900-\u097F]+)"),
            ("user", "person", "name", "hi", r"(?:मेरा\s+नाम\s+\S+\s+नहीं[,\s]+|मेरा\s+नाम|सही\s+नाम)\s*([A-Za-z0-9_\-\u0900-\u097F]+)"),
        ]
        for ent_id, ent_type, attr, lang, pat in patterns:
            for m in re.finditer(pat, text, re.IGNORECASE):
                self._add_or_supersede(ent_id, ent_type, attr, m.group(1), lang, turn_idx, is_corr, text)

    def query_fact_store(self, query: str) -> Optional[str]:
        q = query.lower()
        if any(w in q for w in ("python", "javascript", "c++", "sorting", "sort a list", "function", "syntax", "algorithm")):
            return None

        attr = None
        if "project code" in q or "project ka code" in q or "प्रोजेक्ट कोड" in query or "प्रयोगशाला का कोड" in query or ("code" in q and "my" in q and "project" in q):
            attr = "project_code"
        elif ("project" in q or "प्रोजेक्ट" in query) and ("naam" in q or "name" in q or "नाम" in query):
            attr = "project_name"
        elif "live" in q or "city" in q or "रहते" in query or "rehte" in q or "kahan" in q or "कहाँ" in query:
            attr = "location"
        elif "my name" in q or "mera naam" in q or "मेरा नाम" in query:
            attr = "name"

        if not attr:
            return None

        active = [f for f in self.facts if f["attribute"] == attr and f["status"] == "active"]
        if not active:
            return None

        if attr in ("project_code", "project_name") and len(active) > 1:
            if re.search(r"(?:second|project\s+b|doosre|दूसरे)", q):
                matches = [f for f in active if f["entity_id"] == "project_2"]
                return str(matches[-1]["value"]) if matches else None
            if re.search(r"(?:first|project\s+a|pehle|पहले)", q):
                matches = [f for f in active if f["entity_id"] == "project_1"]
                return str(matches[-1]["value"]) if matches else None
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
        if not isinstance(data, dict):
            raise ValueError("Invalid conversation state: root must be a JSON object")
        conv_id = data.get("conversation_id", str(uuid.uuid4())[:8])
        archived_summary = data.get("archived_summary", "")
        facts = data.get("facts", [])
        turns = data.get("turns", [])
        if not isinstance(conv_id, str) or not isinstance(archived_summary, str):
            raise ValueError("Invalid conversation_id or archived_summary type")
        if not isinstance(facts, list) or not isinstance(turns, list):
            raise ValueError("Invalid facts or turns type: must be lists")
        for f in facts:
            if not isinstance(f, dict) or not all(k in f for k in ("entity_id", "attribute", "value", "status")):
                raise ValueError("Invalid fact record in imported state")
        for t in turns:
            if not isinstance(t, dict) or "role" not in t:
                raise ValueError("Invalid turn record in imported state")
        self.conversation_id = conv_id
        self.archived_summary = archived_summary
        self.facts = facts
        self.turns = turns

    def build_prompt_ids(self, include_summary: bool = True) -> List[int]:
        budget = max(8, self.max_context_tokens - self.reserve_gen_tokens)
        kept = list(self.turns)
        dropped = []
        while len(kept) > 1:
            txt = self._format_turns(kept, self.archived_summary if include_summary else "")
            ids = [0] + self.tokenizer.encode(txt)
            if len(ids) <= budget:
                break
            dropped.append(kept.pop(0))

        if dropped and include_summary:
            new_bits = [f"{t['role'][0].upper()}: {t['content'][:60]}" for t in dropped]
            combined = (self.archived_summary + " | " + " | ".join(new_bits)).strip(" |")
            # Bound summary to <= 40% of budget
            max_sum_chars = max(40, budget * 2)
            if len(combined) > max_sum_chars:
                combined = combined[-max_sum_chars:]
            self.archived_summary = combined

        summary_ids = self.tokenizer.encode(f"System: {self.archived_summary}\n") if (include_summary and self.archived_summary) else []
        max_sum_toks = max(0, budget - 8)
        if len(summary_ids) > max_sum_toks:
            summary_ids = summary_ids[-max_sum_toks:]
        recent_budget = max(0, budget - 1 - len(summary_ids))
        recent_txt = self._format_turns(kept, "")
        recent_ids = self.tokenizer.encode(recent_txt)[-recent_budget:] if recent_budget > 0 else []
        out = [0] + summary_ids + recent_ids
        return out[:budget]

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
            "budget": self.max_context_tokens - self.reserve_gen_tokens,
            "turns": len(self.turns),
            "has_summary": bool(self.archived_summary),
            "active_facts": sum(1 for f in self.facts if f["status"] == "active"),
            "superseded_facts": sum(1 for f in self.facts if f["status"] == "superseded"),
        }
