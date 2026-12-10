"""Colab + Kaggle Ready Training Script for ChakrGenesis 300M (FP16 AMP + Resume)."""
import argparse
import json
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "chakr_300m"))

from model_300m import build_300m_model
from tokenization_chakrview import load_tokenizer_artifacts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-dir", type=str, default="checkpoints/chakr_300m")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--hf-repo", type=str, default="")
    parser.add_argument("--hf-token", type=str, default="")
    args = parser.parse_args()
    hf_token = args.hf_token or os.environ.get("HF_TOKEN", "")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / "chakr_300m_latest.pt"

    model = build_300m_model().to(device)
    print(f"Loaded ChakrGenesis300M on {device} | params={sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1, fused=(device == "cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    start_step = 0
    if not ckpt_path.exists() and args.hf_repo:
        try:
            from huggingface_hub import hf_hub_download
            dl = hf_hub_download(repo_id=args.hf_repo, filename="chakr_300m_latest.pt", token=hf_token or None, local_dir=str(save_dir))
            print(f"Downloaded checkpoint from HF Hub: {dl}")
        except Exception as e:
            print(f"HF Hub download skipped ({e})")
    if ckpt_path.exists():
        st = torch.load(str(ckpt_path), map_location=device, weights_only=True)
        model.load_state_dict(st["model_state_dict"])
        opt.load_state_dict(st["optimizer_state_dict"])
        start_step = st.get("step", 0)
        print(f"Resumed from step {start_step}")

    from datasets import load_dataset
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    ds = load_dataset("HuggingFaceTB/cosmopedia", "web_samples_v2", split="train", streaming=True)
    it = iter(ds)
    token_buf = []

    def next_packed_batch():
        nonlocal token_buf
        while len(token_buf) < args.batch_size * args.seq_len:
            txt = next(it).get("text", "")
            if txt:
                token_buf.extend([0] + tok.encode(txt) + [2])
        batch_ids = [token_buf[i * args.seq_len : (i + 1) * args.seq_len] for i in range(args.batch_size)]
        token_buf = token_buf[args.batch_size * args.seq_len :]
        return torch.tensor(batch_ids, dtype=torch.long, device=device)

    model.train()
    t0 = time.time()
    for step in range(start_step + 1, args.steps + 1):
        opt.zero_grad()
        total_loss = 0.0
        for _ in range(args.grad_accum):
            x = next_packed_batch()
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
            print(json.dumps({"step": step, "loss": round(total_loss, 4), "elapsed_s": round(time.time() - t0, 1)}))
            torch.save({"step": step, "model_state_dict": model.state_dict(), "optimizer_state_dict": opt.state_dict()}, ckpt_path)
            if args.hf_repo and hf_token and (step % 100 == 0 or step == args.steps):
                try:
                    from huggingface_hub import HfApi
                    api = HfApi(token=hf_token)
                    api.create_repo(repo_id=args.hf_repo, exist_ok=True, private=True)
                    api.upload_file(path_or_fileobj=str(ckpt_path), path_in_repo="chakr_300m_latest.pt", repo_id=args.hf_repo)
                    api.super_squash_history(repo_id=args.hf_repo, repo_type="model")
                    print(f"Synced step {step} to HF Hub: {args.hf_repo}")
                except Exception as e:
                    print(f"HF Hub upload warning: {e}")


if __name__ == "__main__":
    main()
