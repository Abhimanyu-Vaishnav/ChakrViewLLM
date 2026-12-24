"""Local interactive Personal Agent chat for ChakrGenesis300M SFT model."""
import argparse
import difflib
import html
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT / "experiments" / "chakr_300m"))
sys.path.insert(0, str(PKG_DIR))

from model_300m import build_300m_model
from tokenization_chakrview import load_tokenizer_artifacts


@torch.inference_mode()
def generate_reply(model, tok, prompt: str, device: str, max_new_tokens: int = 120, temp: float = 0.5, top_k: int = 40, rep_penalty: float = 1.2) -> str:
    ids = ([0] + tok.encode(prompt))[-400:]
    cur_input = torch.tensor([ids], dtype=torch.long, device=device)
    past_kv = None
    generated = []
    recent = list(ids[-64:])
    for _ in range(max_new_tokens):
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            out = model(cur_input, past_kv=past_kv, use_cache=True)
            logits = out[0][:, -1, :] / max(temp, 1e-5)
            past_kv = out[1]
        if rep_penalty != 1.0:
            for tid in set(recent[-64:]):
                logits[0, tid] = logits[0, tid] / rep_penalty if logits[0, tid] > 0 else logits[0, tid] * rep_penalty
        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("Inf")
        probs = torch.softmax(logits, dim=-1)
        next_id = int(torch.multinomial(probs, num_samples=1).item())
        if next_id == 2:
            break
        generated.append(next_id)
        recent.append(next_id)
        cur_input = torch.tensor([[next_id]], dtype=torch.long, device=device)
    text = tok.decode(generated)
    return text.split("\nUser:")[0].strip()


def web_search_verified(query: str):
    """Multi-source web search with relevance scoring & confidence estimation."""
    clean_q = re.sub(r"\b(what is|who is|explain|tell me about|kya hai|kaun hai|define|how does|and its working|working of)\b", "", query, flags=re.I).strip(" ?.,")
    q = clean_q or query
    q_exp = re.sub(r"\bcpu\b", "central processing unit", q, flags=re.I)
    q_exp = re.sub(r"\bai\b", "artificial intelligence", q_exp, flags=re.I)
    sources, parts = [], []
    try:
        url = f"https://api.duckduckgo.com/?q={urllib.parse.quote(q_exp)}&format=json&no_html=1&skip_disambig=1"
        req = urllib.request.Request(url, headers={"User-Agent": "ChakrViewAgent/1.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        if data.get("AbstractText"):
            parts.append(html.unescape(data["AbstractText"]))
            sources.append("DuckDuckGo")
    except Exception:
        pass
    try:
        wp_url = f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={urllib.parse.quote(q_exp)}&srinfo=suggestion&format=json&srlimit=3"
        with urllib.request.urlopen(urllib.request.Request(wp_url, headers={"User-Agent": "ChakrViewAgent/1.0"}), timeout=8) as resp:
            wp = json.loads(resp.read().decode("utf-8", errors="ignore"))
        hits = (wp.get("query") or {}).get("search") or []
        if not hits:
            sug = ((wp.get("query") or {}).get("searchinfo") or {}).get("suggestion")
            if sug:
                wp_url2 = f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={urllib.parse.quote(sug)}&format=json&srlimit=1"
                with urllib.request.urlopen(urllib.request.Request(wp_url2, headers={"User-Agent": "ChakrViewAgent/1.0"}), timeout=8) as resp2:
                    hits = (json.loads(resp2.read().decode("utf-8", errors="ignore")).get("query") or {}).get("search") or []
        if hits:
            title = hits[0]["title"]
            sum_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(title.replace(' ', '_'))}"
            with urllib.request.urlopen(urllib.request.Request(sum_url, headers={"User-Agent": "ChakrViewAgent/1.0"}), timeout=8) as sresp:
                sdata = json.loads(sresp.read().decode("utf-8", errors="ignore"))
            if sdata.get("extract"):
                parts.append(sdata["extract"])
                sources.append(f"Wikipedia:{title}")
    except Exception:
        pass
    if not parts:
        try:
            ddg_url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote(q_exp)}"
            req = urllib.request.Request(ddg_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                body = resp.read().decode("utf-8", errors="ignore")
            snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', body, flags=re.S)
            for s in snippets[:3]:
                clean_s = html.unescape(re.sub(r"<[^>]+>", "", s)).strip()
                if clean_s:
                    parts.append(clean_s)
            if parts:
                sources.append("DuckDuckGo-Web")
        except Exception:
            pass
    text = "\n".join(parts).strip()
    if not text:
        return "", 0.0, []
    rel = verify_relevance(query, text)
    conf = min(1.0, (0.5 if rel else 0.2) + 0.25 * len(sources))
    return text, conf, sources


def web_search(query: str) -> str:
    text, _, _ = web_search_verified(query)
    return text


DEFAULT_LANG_PACKS = {
    "hinglish": {
        "Key points:": "Mukhya baatein:",
        "The result of": "Iska result",
        "is": "hai",
        "I don't have a verified answer": "Mere paas iska verified jawab nahi hai",
        "Hello!": "Namaste!",
    },
    "hi": {
        "Key points:": "मुख्य बिंदु:",
        "The result of": "परिणाम:",
        "is": "है",
        "Hello!": "नमस्ते!",
    },
}


def load_lang_packs(lp_path: Path) -> dict:
    if lp_path.exists():
        try:
            return json.loads(lp_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    lp_path.parent.mkdir(parents=True, exist_ok=True)
    lp_path.write_text(json.dumps(DEFAULT_LANG_PACKS, ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(DEFAULT_LANG_PACKS)


def detect_language(text: str) -> str:
    if any("\u0900" <= c <= "\u097f" for c in text):
        return "hi"
    if any(w in text.lower() for w in ["kya", "kaun", "kaise", "hai", "batao", "mujhe", "hindi", "samjhao", "sunao", "jod", "ghata", "kitna", "kitne", "agr", "agar"]):
        return "hinglish"
    return "en"


def apply_lang_pack(text: str, lang: str, packs: dict) -> str:
    if lang == "en" or lang not in packs:
        return text
    out = text
    for src, dst in packs[lang].items():
        out = re.sub(rf"\b{re.escape(src)}\b", dst, out) if src.isalnum() else out.replace(src, dst)
    return out


def extract_summary_extractive(text: str, max_sents: int = 5) -> str:
    """Summarize pasted text or file content directly from its own sentences (zero hallucination)."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ")) if len(s.strip()) > 20]
    if not sents:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return "\n".join(f"- {ln}" for ln in lines[:max_sents]) if lines else text[:400]
    if len(sents) <= max_sents:
        return "\n".join(f"- {s}" for s in sents)
    step = max(1, len(sents) // max_sents)
    picked = sents[::step][:max_sents]
    return "\n".join(f"- {s}" for s in picked)


def read_any_file(fpath: Path) -> str:
    """Read text, code, PDF (if pypdf installed), or binary/PSD metadata."""
    ext = fpath.suffix.lower()
    if ext == ".pdf":
        try:
            import pypdf
            reader = pypdf.PdfReader(str(fpath))
            return "\n".join((p.extract_text() or "") for p in reader.pages[:10]).strip()
        except Exception:
            return f"[PDF File: {fpath.name}, size={fpath.stat().st_size} bytes. Install 'pypdf' for full text extraction.]"
    raw = fpath.read_bytes()
    if b"\x00" in raw[:512]:
        return f"[Binary File: {fpath.name} ({ext or 'unknown'}), size={len(raw):,} bytes]"
    return raw.decode("utf-8", errors="ignore")


def auto_route_tool(text: str) -> str:
    """Automatically map clear natural-language intents to slash commands."""
    t = text.strip()
    if t.startswith("/"):
        return t
    low = t.lower()
    if low in ("exit", "quit", "bye exit"):
        return "/exit"
    if low in ("reset", "reset chat", "clear chat", "clear history"):
        return "/reset"
    m = re.match(r"^(?:turn\s+)?humor\s+(on|off)$", low)
    if m:
        return f"/humor {m.group(1)}"
    m = re.match(r"^(?:set\s+)?think(?:ing)?(?:\s+level)?(?:\s+to)?\s+(low|medium|high)$", low)
    if m:
        return f"/think {m.group(1)}"
    m = re.match(r"^(?:switch\s+)?user(?:\s+to)?\s+([a-zA-Z0-9_-]+)$", t, flags=re.I)
    if m:
        return f"/user {m.group(1)}"
    m = re.match(r"^(?:search|google|find online)\s+(.+)$", t, flags=re.I)
    if m:
        return f"/search {m.group(1).strip()}"
    m = re.match(r"^(?:summarize|summary of)(?:\s+this)?\s*[:\-]?\s+(.+)$", t, flags=re.I)
    if m:
        return f"/summarize {m.group(1).strip()}"
    m = re.match(r"^(?:run python|run py|execute python)\s+(.+)$", t, flags=re.I)
    if m:
        return f"/run_py {m.group(1).strip()}"
    m = re.match(r"^(?:read|open|analyze)\s+([\w./\\-]+\.\w+)$", t, flags=re.I)
    if m:
        return f"/doc {m.group(1).strip()}"
    return t


def normalize_user_query(text: str) -> str:
    """Fix common spelling mistakes and shorthand grammar so downstream tools understand user intent."""
    fixes = {
        "waht": "what", "wht": "what", "wat": "what", "hw": "how", "hwo": "how",
        "whu": "who", "woh": "who", "tel": "tell", "expalin": "explain",
        "explane": "explain", "defne": "define", "centeral": "central",
        "photosystesis": "photosynthesis", "fibbonacci": "fibonacci",
        "u": "you", "r": "are", "ur": "your", "pls": "please", "plz": "please",
        "btao": "batao", "btado": "batao", "muje": "mujhe", "smjhao": "samjhao",
    }
    words = text.split()
    out = []
    for w in words:
        lw = w.lower()
        core = lw.strip("?.!,")
        if core in fixes:
            out.append(lw.replace(core, fixes[core], 1))
        else:
            out.append(w)
    res = " ".join(out)
    res = re.sub(r"\bkya h\b", "kya hai", res, flags=re.I)
    return res


def try_safe_math(text: str):
    word_nums = {
        "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
        "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
        "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15",
        "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
        "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
        "eighty": "80", "ninety": "90", "hundred": "100", "thousand": "1000",
    }
    s = text.lower()
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s+me\s+(\d+(?:\.\d+)?)\s+jod(?:\s+de|\s+do)?\b", r"\1 + \2", s)
    s = re.sub(r"\b(plus|add|aur|jod)\b", "+", s)
    s = re.sub(r"\b(minus|subtract|ghata)\b", "-", s)
    s = re.sub(r"\b(multiplied by|times|into|guna)\b", "*", s)
    s = re.sub(r"\b(divided by|upon|by)\b", "/", s)
    for w, d in word_nums.items():
        s = re.sub(rf"\b{w}\b", d, s)
    m = re.search(r"((?:\d+(?:\.\d+)?|\()\s*(?:[+\-*/%]\s*(?:\d+(?:\.\d+)?|\)|\()\s*)+)", s)
    if not m:
        return None
    expr = m.group(1).strip()
    if not re.fullmatch(r"[\d\s+\-*/%.()]+", expr):
        return None
    try:
        res = eval(expr, {"__builtins__": {}}, {})
    except ZeroDivisionError:
        return f"The result of {expr} is undefined (division by zero)."
    except Exception:
        return None
    if isinstance(res, float) and res.is_integer():
        res = int(res)
    return f"The result of {expr} is {res}."


def load_memory(mem_path: Path) -> list:
    if not mem_path.exists():
        return []
    items = []
    for line in mem_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.strip():
            try:
                items.append(json.loads(line))
            except Exception:
                pass
    return items


def search_memory(items: list, query: str):
    stop = {"what", "is", "the", "a", "an", "who", "how", "tell", "me", "about", "kya", "hai", "kaun", "am", "i", "do", "you", "know", "define", "explain", "can", "are", "in", "of", "to", "for"}
    q_clean = query.lower().strip()
    q_words = {w for w in re.findall(r"\w+", q_clean) if w not in stop and (len(w) >= 3 or w in {"ai", "ml", "os", "pc"})}
    best, best_score = None, 0.0
    for it in items:
        it_q = it.get("q", "").lower().strip()
        fuzzy = difflib.SequenceMatcher(None, q_clean, it_q).ratio()
        k_words = {w for w in re.findall(r"\w+", it_q) if w not in stop and (len(w) >= 3 or w in {"ai", "ml", "os", "pc"})}
        overlap = len(q_words & k_words) / max(1, len(q_words | k_words)) if (q_words and k_words) else 0.0
        if fuzzy >= 0.85 or overlap >= 0.70:
            score = max(fuzzy, overlap)
            if score > best_score:
                best, best_score = it, score
    return best


def verify_relevance(query: str, text: str) -> bool:
    """Verify fetched info actually relates to the query's key terms (fuzzy-tolerant)."""
    stop = {"what", "is", "the", "a", "an", "who", "how", "tell", "me", "about", "kya", "hai", "kaun", "explain", "define", "can", "you", "give", "in", "2", "paragraph", "and", "its", "working"}
    q_words = [w for w in re.findall(r"\w+", query.lower()) if w not in stop and len(w) > 2]
    if not q_words or not text:
        return bool(text)
    t_words = set(re.findall(r"\w+", text.lower()))
    matches = 0
    for qw in q_words:
        if qw in t_words or any(difflib.SequenceMatcher(None, qw, tw).ratio() >= 0.8 for tw in t_words):
            matches += 1
    return matches >= max(1, len(q_words) // 2)


def smart_format(query: str, text: str) -> str:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ")) if len(s.strip()) > 20]
    if not sents:
        return text
    q_low = query.lower()
    if "paragraph" in q_low or "para" in q_low:
        mid = max(1, len(sents[:4]) // 2)
        p1 = " ".join(sents[:mid])
        p2 = " ".join(sents[mid:4])
        return f"{p1}\n\n{p2}".strip()
    wants_points = any(w in q_low for w in ["step", "point", "list", "working", "how", "type", "feature"])
    if wants_points and len(sents) >= 2:
        return "\n".join(f"- {s}" for s in sents[:4])
    if len(sents) <= 2:
        return " ".join(sents)
    return f"{sents[0]} {sents[1]}\n\nKey points:\n" + "\n".join(f"- {s}" for s in sents[2:4])


def online_learn_step(model, opt, tok, prompt: str, target: str, device: str):
    p_ids = [0] + tok.encode(prompt)[-256:]
    t_ids = tok.encode(f" {target.strip()}")[:192] + [2]
    ids = p_ids + t_ids
    lbls = [-100] * len(p_ids) + t_ids
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([lbls[1:]], dtype=torch.long, device=device)
    model.train()
    opt.zero_grad()
    with torch.amp.autocast("cuda", enabled=(device == "cuda")):
        out = model(x)
        logits = out[0] if isinstance(out, tuple) else out
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    model.eval()
    return float(loss.item())


def save_memory(mem_path: Path, q: str, a: str):
    mem_path.parent.mkdir(parents=True, exist_ok=True)
    with mem_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"q": q, "a": a}, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoints/chakr_300m/chakr_300m_sft.pt")
    parser.add_argument("--hf-repo", type=str, default="AbhimanyuVaishnav/chakr-300m-ckpt")
    parser.add_argument("--hf-token", type=str, default="")
    parser.add_argument("--think", type=str, default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--humor", action="store_true")
    args = parser.parse_args()
    think_level = args.think
    humor_mode = args.humor
    hf_token = args.hf_token or os.environ.get("HF_TOKEN", "")

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        from huggingface_hub import hf_hub_download
        print(f"Downloading {args.hf_repo}/chakr_300m_sft.pt ...")
        hf_hub_download(repo_id=args.hf_repo, filename="chakr_300m_sft.pt", token=hf_token or None, local_dir=str(ckpt_path.parent))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rl_ckpt = ckpt_path.parent / "chakr_300m_rl.pt"
    load_path = rl_ckpt if rl_ckpt.exists() else ckpt_path
    model = build_300m_model().to(device)
    st = torch.load(str(load_path), map_location=device, weights_only=True)
    model.load_state_dict(st["model_state_dict"])
    model.eval()
    rl_opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    rl_points, rl_updates = 0, 0
    fb_path = ROOT / "memory" / "rl_feedback.jsonl"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    mem_path = ROOT / "memory" / "learned_facts.jsonl"
    learned = load_memory(mem_path)
    active_user = "default"
    user_mem_path = ROOT / "memory" / "users" / f"{active_user}.jsonl"
    user_learned = load_memory(user_mem_path)
    lp_path = ROOT / "memory" / "lang_packs.json"
    lang_packs = load_lang_packs(lp_path)
    active_lang = "auto"
    print(f"ChakrGenesis300M Personal Agent ready on {device} | params={sum(p.numel() for p in model.parameters()):,} | learned={len(learned)} | user={active_user} | langs={list(lang_packs.keys())}")
    print("Commands: '/search <q>', '/doc <path>', '/write <path> <text>', '/summarize <text>', '/run_py <code>', '/user <name>', '/think <low|med|high>', '/lang <auto|code>', '/humor <on|off>', '/reset', '/exit'\n")

    history = ""
    while True:
        user_msg = input("You: ").strip()
        if not user_msg:
            continue
        user_msg = normalize_user_query(user_msg)
        routed = auto_route_tool(user_msg)
        if routed != user_msg:
            print(f"[Think] Auto-selected tool: {routed.split()[0]}")
            user_msg = routed
        if user_msg.lower() == "/exit":
            if rl_updates > 0:
                torch.save({"model_state_dict": model.state_dict()}, rl_ckpt)
                print(f"Saved {rl_updates} online RL updates to {rl_ckpt.name}.")
            break
        if user_msg.lower().startswith("/humor"):
            hm = user_msg[6:].strip().lower()
            if hm in ("on", "off"):
                humor_mode = hm == "on"
                print(f"Humor mode: {'ON' if humor_mode else 'OFF'}\n")
            else:
                print(f"Humor mode is {'ON' if humor_mode else 'OFF'} (use: /humor on | off)\n")
            continue
        if user_msg.lower().startswith("/lang"):
            lc = user_msg[5:].strip().lower()
            if lc == "auto" or lc in lang_packs or lc == "en":
                active_lang = lc
                print(f"Language mode set to: {active_lang}\n")
            else:
                print(f"Unknown lang '{lc}'. Available: auto, en, {', '.join(lang_packs.keys())}\n")
            continue
        if user_msg.lower().startswith("/teach_lang "):
            parts = user_msg[12:].strip().split(" ", 1)
            if len(parts) == 2 and "=" in parts[1]:
                lc, mapping = parts[0].lower(), parts[1]
                src, dst = [x.strip() for x in mapping.split("=", 1)]
                lang_packs.setdefault(lc, {})[src] = dst
                lp_path.write_text(json.dumps(lang_packs, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"Taught '{lc}': '{src}' -> '{dst}' (saved to {lp_path.name})\n")
            else:
                print("Usage: /teach_lang <code> <english_phrase>=<target_phrase>\n")
            continue
        if user_msg.lower().startswith("/think"):
            lvl = user_msg[6:].strip().lower()
            if lvl in ("low", "medium", "high"):
                think_level = lvl
                print(f"Thinking level set to: {think_level}\n")
            else:
                print(f"Current thinking level: {think_level} (use: /think low | medium | high)\n")
            continue
        if user_msg.lower() == "/reset":
            history = ""
            print("Conversation reset.\n")
            continue

        if user_msg.lower().startswith("/search "):
            q = user_msg[8:].strip()
            allow = input(f"ChakrView: Allow web search for '{q}'? [y/n]: ").strip().lower()
            if allow == "y":
                info = web_search(q)
                print(f"\n[Web Info]\n{info}\n")
                prompt = f"User: Based on this verified info:\n{info[:800]}\nSummarize clearly for: {q}\nAssistant:"
                reply = generate_reply(model, tok, prompt, device)
                print(f"ChakrView: {reply}\n")
            else:
                print("ChakrView: Web search cancelled.\n")
            continue

        if user_msg.lower().startswith("/edit_py "):
            parts = user_msg[9:].strip().split(" ", 1)
            if len(parts) == 2 and "=>" in parts[1]:
                epath = Path(parts[0])
                old_s, new_s = [x.strip() for x in parts[1].split("=>", 1)]
                if epath.exists():
                    txt = epath.read_text(encoding="utf-8", errors="ignore")
                    if old_s in txt:
                        epath.write_text(txt.replace(old_s, new_s, 1), encoding="utf-8")
                        print(f"ChakrView: Updated {epath} ('{old_s}' -> '{new_s}').\n")
                    else:
                        print(f"ChakrView: Target snippet not found in {epath}.\n")
                else:
                    print(f"ChakrView: File not found: {epath}\n")
            else:
                print("Usage: /edit_py <path> <old_text> => <new_text>\n")
            continue
        if user_msg.lower().startswith("/run_py "):
            code = user_msg[8:].strip()
            import subprocess
            try:
                res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=5)
                out = (res.stdout or "") + (res.stderr or "")
                print(f"[Think] Executed Python snippet (exit={res.returncode}).\nChakrView:\n{out.strip() or '(no output)'}\n")
            except subprocess.TimeoutExpired:
                print("ChakrView: Python execution timed out (5s limit).\n")
            continue
        if user_msg.lower().startswith("/user "):
            uname = re.sub(r"[^a-zA-Z0-9_-]", "", user_msg[6:].strip()) or "default"
            active_user = uname
            user_mem_path = ROOT / "memory" / "users" / f"{active_user}.jsonl"
            user_learned = load_memory(user_mem_path)
            print(f"Switched user profile to '{active_user}' ({len(user_learned)} user memories).\n")
            continue
        if user_msg.lower().startswith("/write "):
            parts = user_msg[7:].strip().split(" ", 1)
            if len(parts) == 2:
                wpath = Path(parts[0])
                wpath.parent.mkdir(parents=True, exist_ok=True)
                wpath.write_text(parts[1], encoding="utf-8")
                print(f"ChakrView: Written {len(parts[1])} chars to {wpath}\n")
            else:
                print("Usage: /write <path> <content>\n")
            continue
        if user_msg.lower().startswith("/summarize "):
            raw_txt = user_msg[11:].strip()
            summary = extract_summary_extractive(raw_txt)
            save_memory(user_mem_path, f"summary: {raw_txt[:60]}", summary)
            user_learned.append({"q": f"summary: {raw_txt[:60]}", "a": summary})
            print(f"[Think] Summarized & saved to '{active_user}' user memory.\nChakrView:\n{summary}\n")
            continue
        if user_msg.lower().startswith("/doc "):
            parts = user_msg[5:].strip().split(" ", 1)
            fpath = Path(parts[0])
            if not fpath.exists():
                print(f"ChakrView: File not found: {fpath}\n")
                continue
            doc_text = read_any_file(fpath)
            summary = extract_summary_extractive(doc_text)
            save_memory(user_mem_path, f"file: {fpath.name}", summary)
            user_learned.append({"q": f"file: {fpath.name}", "a": summary})
            print(f"[Think] Analyzed {fpath.name} ({len(doc_text)} chars) & saved summary to '{active_user}' memory.\nChakrView:\n{summary}\n")
            continue

        target_lang = detect_language(user_msg) if active_lang == "auto" else active_lang
        if any(w in user_msg.lower() for w in ["joke", "funny", "hasao", "chutkula"]):
            jokes_by_lang = {
                "hi": [
                    "एक प्रोग्रामर ने फ्रिज खोला और बोला: 'Error 404: खाना नहीं मिला!'",
                    "AI और इंसान में क्या फर्क है? इंसान गलती करके 'sorry' बोलता है, AI गलती करके 'hallucination' बोलता है!",
                ],
                "hinglish": [
                    "Ek programmer ne fridge khola aur bola: 'Error 404: Khana not found!'",
                    "AI aur insaan me kya farak hai? Insaan galti karke bolta hai 'sorry', AI galti karke bolta hai 'hallucination'!",
                ],
                "en": [
                    "Why do programmers prefer dark mode? Because light attracts bugs!",
                    "I told my CPU a joke about caching... it didn't get it the first time, but the second time was instant!",
                ],
            }
            import random
            j = random.choice(jokes_by_lang.get(target_lang, jokes_by_lang["en"]))
            print(f"ChakrView: {j}\n")
            history = f"{history}User: {user_msg}\nAssistant: {j}\n"[-1500:]
            continue
        math_ans = try_safe_math(user_msg)
        if math_ans:
            math_ans = apply_lang_pack(math_ans, target_lang, lang_packs)
            print(f"[Think] Detected arithmetic expression. Computing exact result.\nChakrView: {math_ans}\n")
            history = f"{history}User: {user_msg}\nAssistant: {math_ans}\n"[-1500:]
            continue

        mem_hit = search_memory(user_learned, user_msg) or search_memory(learned, user_msg)
        if mem_hit:
            formatted = apply_lang_pack(smart_format(user_msg, mem_hit["a"]), target_lang, lang_packs)
            print(f"[Think] Found verified answer in Permanent Memory (survives /reset). Formatted per request.\nChakrView:\n{formatted}\n")
            history = f"{history}User: {user_msg}\nAssistant: {formatted}\n"[-1500:]
            continue

        is_hinglish = any(w in user_msg.lower() for w in ["kya", "kaun", "kaise", "hai", "btao", "batao", "muje", "mujhe", "hindi"])
        is_factual = any(w in user_msg.lower() for w in ["what is", "who is", "explain", "tell me about", "kya hai", "kaun hai", "define", "how does"])
        if is_factual:
            print("[Think] Not found in Permanent Memory. Requesting user permission for web search.")
            perm_msg = (
                "ChakrView: Mere database me is question ka verified answer nahi hai. Kya mujhe internet pe search karne ki permission hai? [y/n]: "
                if is_hinglish
                else "ChakrView: I don't have a verified answer for this in my database. May I search the internet? [y/n]: "
            )
            allow = input(perm_msg).strip().lower()
            if allow == "y":
                info, conf, sources = web_search_verified(user_msg)
                if info and conf >= 0.6 and verify_relevance(user_msg, info):
                    save_memory(mem_path, user_msg, info)
                    learned.append({"q": user_msg, "a": info})
                    formatted = smart_format(user_msg, info)
                    print(f"\n[Think] Verified via {', '.join(sources)} (confidence={conf:.0%}) and saved to Permanent Memory.\nChakrView:\n{formatted}\n")
                    history = f"{history}User: {user_msg}\nAssistant: {formatted}\n"[-1500:]
                elif info:
                    print("\n[Think] Verification failed: fetched result looks doubtful/unrelated. Not saving to Permanent Memory.\nChakrView: I found a result online, but it looks doubtful or unrelated to your question, so I did not save it. Please rephrase or check the spelling.\n")
                else:
                    print("\nChakrView: Sorry, I could not find a verified summary online for that query.\n")
                continue

        if think_level == "high":
            print(f"[Think:High] Analyzing intent -> checking math/memory/factual -> critical reasoning.")
            prompt = f"{history}User: {user_msg}\nAssistant (think step-by-step critically, be accurate and concise):"
            reply = generate_reply(model, tok, prompt, device, max_new_tokens=200, temp=0.45)
        elif think_level == "low":
            prompt = f"{history}User: {user_msg}\nAssistant:"
            reply = generate_reply(model, tok, prompt, device, max_new_tokens=90, temp=0.4)
        else:
            print("[Think:Medium] Generating response from ChakrGenesis300M weights + temporary session context.")
            prompt = f"{history}User: {user_msg}\nAssistant:"
            reply = generate_reply(model, tok, prompt, device)
        print(f"ChakrView: {reply}\n")
        fb = input("Feedback [+ good / - bad / Enter skip]: ").strip()
        if fb == "+":
            rl_points += 1
            if len(reply.strip()) >= 4:
                save_memory(fb_path, user_msg, reply)
                print(f"[RL] +1 point (Total: {rl_points}) | Queued for safe offline DPO (no live weight overwrite).\n")
            else:
                print(f"[RL] +1 point (Total: {rl_points}) | Skipped saving too-short reply.\n")
            history = f"{prompt} {reply}\n"
        elif fb == "-":
            rl_points -= 1
            better = input("Better answer (or Enter to skip): ").strip()
            if len(better) >= 4:
                save_memory(fb_path, user_msg, better)
                print(f"[RL] -1 point (Total: {rl_points}) | Correction queued for safe offline DPO.\n")
                history = f"{prompt} {better}\n"
            else:
                print(f"[RL] -1 point (Total: {rl_points}) | Not saved (empty/too short).\n")
                history = f"{prompt} {reply}\n"
        else:
            history = f"{prompt} {reply}\n"
        history = history[-1500:]


if __name__ == "__main__":
    main()
