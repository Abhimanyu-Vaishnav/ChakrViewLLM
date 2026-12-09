"""Colab/Kaggle Stage 2 Conversational SFT for ChakrGenesis300M."""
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

IDENTITY_EXAMPLES = [
    "User: Who are you?\nAssistant: <think>The user is asking about my identity.</think>\nI am ChakrView, a 253M-parameter conversational AI built from scratch for low-resource hardware.",
    "User: Tum kaun ho?\nAssistant: <think>User Hinglish me pooch raha hai.</think>\nMain ChakrView hoon, ek lightweight conversational AI model jo scratch se banaya gaya hai.",
    "User: Hello kaise ho?\nAssistant: <think>Friendly Hinglish greeting.</think>\nMain bilkul badhiya hoon! Batao, aaj main tumhari kya madad kar sakta hoon?",
    "User: Explain what a CPU does.\nAssistant: <think>Simple technical explanation needed.</think>\nA CPU (Central Processing Unit) is the brain of a computer. It fetches instructions from memory, decodes them, and executes them to run programs.",
]


def _format_smoltalk(row):
    msgs = row.get("messages") or []
    parts = []
    for m in msgs:
        role = "User" if m.get("role") == "user" else "Assistant"
        parts.append(f"{role}: {m.get('content', '').strip()}")
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-dir", type=str, default="checkpoints/chakr_300m")
    parser.add_argument("--steps", type=int, default=1000)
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

    if not base_ckpt.exists() and not sft_ckpt.exists() and args.hf_repo:
        from huggingface_hub import hf_hub_download
        dl = hf_hub_download(repo_id=args.hf_repo, filename="chakr_300m_latest.pt", token=hf_token or None, local_dir=str(save_dir))
        print(f"Downloaded base checkpoint: {dl}")

    model = build_300m_model().to(device)
    load_path = sft_ckpt if sft_ckpt.exists() else base_ckpt
    st = torch.load(str(load_path), map_location=device, weights_only=True)
    model.load_state_dict(st["model_state_dict"])
    print(f"Loaded {load_path.name} on {device} | params={sum(p.numel() for p in model.parameters()):,}")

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
            batch_ids = []
            while len(batch_ids) < args.batch_size:
                if acc_i == 0 and len(batch_ids) == 0 and step % 5 == 0:
                    txt = IDENTITY_EXAMPLES[(step // 5) % len(IDENTITY_EXAMPLES)]
                else:
                    txt = _format_smoltalk(next(it))
                ids = [0] + tok.encode(txt)[: args.seq_len - 1]
                if len(ids) >= 24:
                    ids = ids + [2] * (args.seq_len - len(ids))
                    batch_ids.append(ids[: args.seq_len])
            x = torch.tensor(batch_ids, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                out = model(x[:, :-1])
                logits = out[0] if isinstance(out, tuple) else out
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1))
            scaler.scale(loss / args.grad_accum).backward()
            total_loss += float(loss.item()) / args.grad_accum

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step % 50 == 0 or step == args.steps:
            print(json.dumps({"sft_step": step, "loss": round(total_loss, 4), "elapsed_s": round(time.time() - t0, 1)}))
            if step % 200 == 0 or step == args.steps:
                torch.save({"step": step, "model_state_dict": model.state_dict()}, sft_ckpt)
                if args.hf_repo and hf_token and step == args.steps:
                    from huggingface_hub import HfApi
                    api = HfApi(token=hf_token)
                    api.upload_file(path_or_fileobj=str(sft_ckpt), path_in_repo="chakr_300m_sft.pt", repo_id=args.hf_repo)
                    print(f"Uploaded SFT model to HF Hub: {args.hf_repo}/chakr_300m_sft.pt")


if __name__ == "__main__":
    main()
