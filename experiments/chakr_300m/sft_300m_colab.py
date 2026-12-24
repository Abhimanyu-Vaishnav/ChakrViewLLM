"""Colab/Kaggle Stage 2 Conversational SFT for ChakrGenesis300M (with Assistant-only loss masking)."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT / "experiments" / "chakr_300m"))
sys.path.insert(0, str(PKG_DIR))

from model_300m import build_300m_model
from tokenization_chakrview import load_tokenizer_artifacts

CONVO_EXAMPLES = [
    ("hello", "Hello! How can I help you today?"),
    ("hi", "Hi there! What would you like to talk about?"),
    ("who are you?", "I am ChakrView, a 253M-parameter conversational AI built from scratch for low-resource hardware."),
    ("tum kaun ho?", "Main ChakrView hoon, ek lightweight conversational AI model jo scratch se banaya gaya hai."),
    ("kaise ho?", "Main bilkul badhiya hoon! Batao, aaj main tumhari kya madad kar sakta hoon?"),
    ("kya tumhe hindi aati hai?", "Haan, mujhe Hindi aur Hinglish dono aati hai! Batao kya poochna hai?"),
    ("can you tell me about cpu?", "A CPU (Central Processing Unit) is the brain of a computer. It fetches instructions from memory, decodes them, and executes them to run programs."),
    ("muje cpu ke bare me btao", "CPU computer ka brain hota hai jo memory se instructions lekar unhe decode aur execute karta hai."),
    ("can you tell me about internet?", "The internet is a global network of connected computers that share information and allow us to browse websites, send messages, and access cloud services."),
    ("remember my name Abhimanyu\nAssistant: Got it, Abhimanyu! I will remember your name.\nUser: what is my name?", "Your name is Abhimanyu."),
    ("my name is Abhimanyu Vaishnav\nAssistant: Nice to meet you, Abhimanyu Vaishnav!\nUser: who am i?", "You are Abhimanyu Vaishnav."),
    ("what is artificial intelligence?", "Artificial Intelligence (AI) is the simulation of human intelligence by machines, enabling them to learn, reason, and solve problems."),
    ("what is machine learning?", "Machine Learning is a subset of AI where computers learn patterns from data instead of being explicitly programmed for every rule."),
    ("tell me about chakrview", "ChakrView is a 253M-parameter Small Language Model built from scratch to run efficiently on low-resource hardware."),
    ("what can you do?", "I can answer questions, chat in English and Hinglish, do arithmetic, search the web with your permission, and learn from your feedback."),
    ("tell me a joke", "Why do programmers prefer dark mode? Because light attracts bugs!"),
    ("ek joke sunao", "Ek programmer ne fridge khola aur bola: 'Error 404: Khana not found!'"),
    ("i have 5 bananas and i give 1 to my friend, how many are left?", "You have 4 bananas left (5 - 1 = 4)."),
    ("i had 10 cars and now only 1 is left, how many did i lose?", "You lost 9 cars (10 - 1 = 9)."),
    ("what comes before 100?", "99 comes right before 100."),
    ("what is 20 + 10?", "20 + 10 equals 30."),
    ("do you know who won yesterday's match?", "I don't have live match results in my local memory. If you allow me, I can search the internet for you."),
    ("who is the current president of mars?", "There is no president of Mars. Mars is a planet with no human government."),
    ("write a python program to add two numbers", "```python\na = 5\nb = 3\nprint(a + b)\n```"),
    ("define a bug in software", "A software bug is an error or flaw in a program that causes it to produce an incorrect or unexpected result."),
    ("thanks", "You're welcome! Let me know if you need anything else."),
    ("shukriya", "Koi baat nahi! Jab bhi madad chahiye ho, pooch lena."),
    ("bye", "Goodbye! Have a great day ahead."),
]


def _encode_pair(tok, user_msg: str, assistant_msg: str, seq_len: int):
    prompt_ids = [0] + tok.encode(f"User: {user_msg.strip()}\nAssistant:")
    reply_ids = tok.encode(f" {assistant_msg.strip()}") + [2]
    full_ids = (prompt_ids + reply_ids)[:seq_len]
    labels = ([-100] * len(prompt_ids) + reply_ids)[:seq_len]
    pad_len = seq_len - len(full_ids)
    if pad_len > 0:
        full_ids = full_ids + [2] * pad_len
        labels = labels + [-100] * pad_len
    return full_ids, labels


def _extract_pair(row):
    msgs = row.get("messages")
    if isinstance(msgs, list) and len(msgs) >= 2:
        conv_lines = []
        last_assistant = ""
        for m in msgs[:6]:
            role = (m.get("role") or "").lower()
            content = (m.get("content") or "").strip()
            if not content:
                continue
            if role == "user":
                conv_lines.append(f"User: {content}")
            elif role == "assistant":
                last_assistant = content
                conv_lines.append(f"Assistant: {content}")
        if last_assistant and len(conv_lines) >= 2:
            if conv_lines[-1].startswith("Assistant:"):
                prompt_ctx = "\n".join(conv_lines[:-1])
                if prompt_ctx.startswith("User: "):
                    prompt_ctx = prompt_ctx[6:]
                return prompt_ctx, last_assistant
    inst = (row.get("instruction") or "").strip()
    inp = (row.get("input") or "").strip()
    out = (row.get("output") or "").strip()
    if inst and out:
        u = f"{inst}\n{inp}".strip() if inp else inst
        return u, out
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-dir", type=str, default="checkpoints/chakr_300m")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--hf-repo", type=str, default="")
    parser.add_argument("--hf-token", type=str, default="")
    args = parser.parse_args()
    hf_token = args.hf_token or os.environ.get("HF_TOKEN", "")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    base_ckpt = save_dir / "chakr_300m_latest.pt"
    sft_ckpt = save_dir / "chakr_300m_sft.pt"

    if not base_ckpt.exists() and args.hf_repo:
        from huggingface_hub import hf_hub_download
        dl = hf_hub_download(repo_id=args.hf_repo, filename="chakr_300m_latest.pt", token=hf_token or None, local_dir=str(save_dir))
        print(f"Downloaded base checkpoint: {dl}")

    model = build_300m_model().to(device)
    st = torch.load(str(base_ckpt), map_location=device, weights_only=True)
    model.load_state_dict(st["model_state_dict"])
    print(f"Loaded {base_ckpt.name} (step {st.get('step', '?')}) on {device} | params={sum(p.numel() for p in model.parameters()):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05, fused=(device == "cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    from datasets import load_dataset
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    it = iter(ds)

    model.train()
    t0 = time.time()
    for step in range(1, args.steps + 1):
        opt.zero_grad()
        total_loss = 0.0
        for acc_i in range(args.grad_accum):
            batch_x, batch_y = [], []
            while len(batch_x) < args.batch_size:
                if acc_i == 0 and len(batch_x) == 0:
                    u, a = CONVO_EXAMPLES[(step - 1) % len(CONVO_EXAMPLES)]
                else:
                    try:
                        row = next(it)
                    except StopIteration:
                        it = iter(ds)
                        row = next(it)
                    pair = _extract_pair(row)
                    if not pair:
                        continue
                    u, a = pair
                ids, lbls = _encode_pair(tok, u, a, args.seq_len)
                batch_x.append(ids)
                batch_y.append(lbls)
            x = torch.tensor(batch_x, dtype=torch.long, device=device)
            y = torch.tensor(batch_y, dtype=torch.long, device=device)
            if (y[:, 1:] != -100).sum() == 0:
                continue
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                out = model(x[:, :-1])
                logits = out[0] if isinstance(out, tuple) else out
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y[:, 1:].reshape(-1), ignore_index=-100)
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss / args.grad_accum).backward()
            total_loss += float(loss.item()) / args.grad_accum

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step % 50 == 0 or step == args.steps:
            print(json.dumps({"sft_step": step, "loss": round(total_loss, 4), "elapsed_s": round(time.time() - t0, 1)}))
            if step % 100 == 0 or step == args.steps:
                torch.save({"step": step, "model_state_dict": model.state_dict()}, sft_ckpt)
                if args.hf_repo and hf_token and step == args.steps:
                    from huggingface_hub import HfApi
                    api = HfApi(token=hf_token)
                    api.upload_file(path_or_fileobj=str(sft_ckpt), path_in_repo="chakr_300m_sft.pt", repo_id=args.hf_repo)
                    print(f"Uploaded SFT model to HF Hub: {args.hf_repo}/chakr_300m_sft.pt")


if __name__ == "__main__":
    main()
