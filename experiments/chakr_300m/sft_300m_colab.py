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
    ("kaise ho chakrview?", "Main bilkul badhiya hoon! Batao, aaj main tumhari kya madad kar sakta hoon?"),
    ("can you tell me about cpu?", "A CPU (Central Processing Unit) is the brain of a computer. It fetches instructions from memory, decodes them, and executes them to run programs."),
    ("cpu kya hai?", "CPU computer ka brain hota hai jo instructions ko fetch, decode aur execute karta hai."),
    ("what is python?", "Python is a popular, easy-to-read programming language used for AI, web development, automation, and data science."),
    ("what is an api?", "An API (Application Programming Interface) is a set of rules that lets different software applications talk to each other."),
    ("tell me a short story in hindi", "Ek baar ek chhota sa robot tha jo sirf 6GB VRAM me chalna chahta tha. Usne har roz thoda-thoda seekha aur aakhir me sabka dost ban gaya."),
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
    msgs = row.get("messages") or []
    for i in range(len(msgs) - 1):
        if msgs[i].get("role") == "user" and msgs[i + 1].get("role") == "assistant":
            u = msgs[i].get("content", "").strip()
            a = msgs[i + 1].get("content", "").strip()
            if u and a:
                return u, a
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

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    from datasets import load_dataset
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    ds = load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True)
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
                    pair = _extract_pair(next(it))
                    if not pair:
                        continue
                    u, a = pair
                ids, lbls = _encode_pair(tok, u, a, args.seq_len)
                batch_x.append(ids)
                batch_y.append(lbls)
            x = torch.tensor(batch_x, dtype=torch.long, device=device)
            y = torch.tensor(batch_y, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                out = model(x[:, :-1])
                logits = out[0] if isinstance(out, tuple) else out
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y[:, 1:].reshape(-1), ignore_index=-100)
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
