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


@torch.no_grad()
def generate_reply(model, tok, prompt: str, device: str, max_new_tokens: int = 120, temp: float = 0.5, top_k: int = 40, rep_penalty: float = 1.2) -> str:
    ids = [0] + tok.encode(prompt)
    x = torch.tensor([ids[-400:]], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            out = model(x)
            logits = (out[0] if isinstance(out, tuple) else out)[:, -1, :] / max(temp, 1e-5)
        if rep_penalty != 1.0:
            for tid in set(x[0, -64:].tolist()):
                logits[0, tid] = logits[0, tid] / rep_penalty if logits[0, tid] > 0 else logits[0, tid] * rep_penalty
        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("Inf")
        probs = torch.softmax(logits, dim=-1)
        next_id = int(torch.multinomial(probs, num_samples=1).item())
        if next_id == 2:
            break
        x = torch.cat([x, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)[:, -512:]
    text = tok.decode(x[0, len(ids[-400:]) :].tolist())
    return text.split("\nUser:")[0].strip()


def web_search(query: str) -> str:
    """Fetch concise web snippets via DuckDuckGo Instant Answer + Wikipedia fallback."""
    clean_q = re.sub(r"\b(what is|who is|explain|tell me about|kya hai|kaun hai|define|how does|and its working|working of)\b", "", query, flags=re.I).strip(" ?.,")
    q = clean_q or query
    q_exp = re.sub(r"\bcpu\b", "central processing unit", q, flags=re.I)
    url = f"https://api.duckduckgo.com/?q={urllib.parse.quote(q)}&format=json&no_html=1&skip_disambig=1"
    req = urllib.request.Request(url, headers={"User-Agent": "ChakrViewAgent/1.0"})
    parts = []
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        if data.get("AbstractText"):
            parts.append(html.unescape(data["AbstractText"]))
        for t in (data.get("RelatedTopics") or [])[:3]:
            if isinstance(t, dict) and t.get("Text"):
                parts.append(html.unescape(t["Text"]))
    except Exception:
        pass
    if not parts:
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
        except Exception:
            pass
    if not parts:
        try:
            ddg_url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote(q)}"
            req = urllib.request.Request(ddg_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                body = resp.read().decode("utf-8", errors="ignore")
            snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', body, flags=re.S)
            for s in snippets[:3]:
                clean_s = html.unescape(re.sub(r"<[^>]+>", "", s)).strip()
                if clean_s:
                    parts.append(clean_s)
        except Exception:
            pass
    return "\n".join(parts).strip()


def try_safe_math(text: str):
    m = re.search(r"(\d+(?:\.\d+)?)\s*([+\-*/])\s*(\d+(?:\.\d+)?)", text)
    if not m:
        return None
    a, op, b = float(m.group(1)), m.group(2), float(m.group(3))
    if op == "+":
        res = a + b
    elif op == "-":
        res = a - b
    elif op == "*":
        res = a * b
    else:
        res = a / b if b != 0 else "undefined (division by zero)"
    if isinstance(res, float) and res.is_integer():
        res = int(res)
    return f"The result of {m.group(1)} {op} {m.group(3)} is {res}."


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
    q_clean = query.lower().strip()
    q_words = set(re.findall(r"\w+", q_clean)) - {"what", "is", "the", "a", "an", "who", "how", "tell", "me", "about", "kya", "hai"}
    best, best_score = None, 0.0
    for it in items:
        it_q = it.get("q", "").lower().strip()
        fuzzy = difflib.SequenceMatcher(None, q_clean, it_q).ratio()
        k_words = set(re.findall(r"\w+", it_q))
        overlap = len(q_words & k_words) / max(1, len(q_words)) if q_words else 0.0
        score = max(fuzzy, overlap)
        if score > best_score and score >= 0.65:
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
    args = parser.parse_args()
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
    print(f"ChakrGenesis300M Personal Agent ready on {device} | params={sum(p.numel() for p in model.parameters()):,} | learned={len(learned)}")
    print("Commands: '/search <query>', '/doc <path> [question]', '/reset', '/exit'\n")

    history = ""
    while True:
        user_msg = input("You: ").strip()
        if not user_msg:
            continue
        if user_msg.lower() == "/exit":
            if rl_updates > 0:
                torch.save({"model_state_dict": model.state_dict()}, rl_ckpt)
                print(f"Saved {rl_updates} online RL updates to {rl_ckpt.name}.")
            break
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

        if user_msg.lower().startswith("/doc "):
            parts = user_msg[5:].strip().split(" ", 1)
            fpath = Path(parts[0])
            question = parts[1] if len(parts) > 1 else "Summarize this document."
            if not fpath.exists():
                print(f"ChakrView: File not found: {fpath}\n")
                continue
            doc_text = fpath.read_text(encoding="utf-8", errors="ignore")[:1200]
            prompt = f"User: Document content:\n{doc_text}\n\n{question}\nAssistant:"
            reply = generate_reply(model, tok, prompt, device)
            print(f"ChakrView: {reply}\n")
            continue

        math_ans = try_safe_math(user_msg)
        if math_ans:
            print(f"[Think] Detected arithmetic expression. Computing exact result.\nChakrView: {math_ans}\n")
            history = f"{history}User: {user_msg}\nAssistant: {math_ans}\n"
            continue

        mem_hit = search_memory(learned, user_msg)
        if mem_hit:
            formatted = smart_format(user_msg, mem_hit["a"])
            print(f"[Think] Found verified answer in Permanent Memory (survives /reset). Formatted per request.\nChakrView:\n{formatted}\n")
            history = f"{history}User: {user_msg}\nAssistant: {formatted}\n"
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
                info = web_search(user_msg)
                if info and verify_relevance(user_msg, info):
                    save_memory(mem_path, user_msg, info)
                    learned.append({"q": user_msg, "a": info})
                    formatted = smart_format(user_msg, info)
                    print(f"\n[Think] Verified relevance and saved raw fact to Permanent Memory.\nChakrView:\n{formatted}\n")
                    history = f"{history}User: {user_msg}\nAssistant: {formatted}\n"
                elif info:
                    print("\n[Think] Verification failed: fetched result looks doubtful/unrelated. Not saving to Permanent Memory.\nChakrView: I found a result online, but it looks doubtful or unrelated to your question, so I did not save it. Please rephrase or check the spelling.\n")
                else:
                    print("\nChakrView: Sorry, I could not find a verified summary online for that query.\n")
                continue

        prompt = f"{history}User: {user_msg}\nAssistant:"
        reply = generate_reply(model, tok, prompt, device)
        print(f"[Think] Generating response from ChakrGenesis300M weights + temporary session context.\nChakrView: {reply}\n")
        fb = input("Feedback [+ good / - bad / Enter skip]: ").strip()
        if fb == "+":
            rl_points += 1
            rl_updates += 1
            loss_val = online_learn_step(model, rl_opt, tok, prompt, reply, device)
            save_memory(fb_path, user_msg, reply)
            print(f"[RL] +1 point (Total: {rl_points}) | Reinforced (loss={loss_val:.3f})\n")
            history = f"{prompt} {reply}\n"
        elif fb == "-":
            rl_points -= 1
            better = input("Better answer (or Enter to skip): ").strip()
            if better:
                rl_updates += 1
                loss_val = online_learn_step(model, rl_opt, tok, prompt, better, device)
                save_memory(fb_path, user_msg, better)
                print(f"[RL] -1 point (Total: {rl_points}) | Learned correction (loss={loss_val:.3f})\n")
                history = f"{prompt} {better}\n"
            else:
                print(f"[RL] -1 point (Total: {rl_points})\n")
                history = f"{prompt} {reply}\n"
        else:
            history = f"{prompt} {reply}\n"
        if rl_updates > 0 and rl_updates % 5 == 0:
            torch.save({"model_state_dict": model.state_dict()}, rl_ckpt)


if __name__ == "__main__":
    main()
