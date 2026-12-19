"""Offline preference/RL fine-tuning for ChakrGenesis300M using memory/rl_feedback.jsonl."""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))

from model_300m import build_300m_model
from tokenization_chakrview import load_tokenizer_artifacts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoints/chakr_300m/chakr_300m_sft.pt")
    parser.add_argument("--fb", type=str, default="memory/rl_feedback.jsonl")
    parser.add_argument("--out", type=str, default="checkpoints/chakr_300m/chakr_300m_rl.pt")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-5)
    args = parser.parse_args()

    fb_path = Path(args.fb)
    if not fb_path.exists():
        print(f"No feedback file found at {fb_path}. Chat with chat_300m.py and give + / - feedback first.")
        return

    pairs = []
    for line in fb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.strip():
            try:
                it = json.loads(line)
                if it.get("q") and it.get("a"):
                    pairs.append((it["q"], it["a"]))
            except Exception:
                pass
    if not pairs:
        print("Feedback file is empty.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_300m_model().to(device)
    st = torch.load(args.ckpt, map_location=device, weights_only=True)
    model.load_state_dict(st["model_state_dict"])
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    model.train()
    for ep in range(1, args.epochs + 1):
        tot = 0.0
        for q, a in pairs:
            p_ids = [0] + tok.encode(f"User: {q.strip()}\nAssistant:")[-256:]
            t_ids = tok.encode(f" {a.strip()}")[:192] + [2]
            ids = p_ids + t_ids
            lbls = [-100] * len(p_ids) + t_ids
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([lbls[1:]], dtype=torch.long, device=device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                out = model(x)
                logits = out[0] if isinstance(out, tuple) else out
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
        print(f"Epoch {ep}/{args.epochs} | avg_loss={tot / len(pairs):.4f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict()}, out_path)
    print(f"Saved offline RL checkpoint to {out_path}")


if __name__ == "__main__":
    main()
