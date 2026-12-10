"""Local interactive chat for ChakrGenesis300M SFT model."""
import argparse
import os
import sys
from pathlib import Path

import torch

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
    model = build_300m_model().to(device)
    st = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    model.load_state_dict(st["model_state_dict"])
    model.eval()
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    print(f"ChakrGenesis300M ready on {device} | params={sum(p.numel() for p in model.parameters()):,}")
    print("Type '/reset' to clear history, '/exit' to quit.\n")

    history = ""
    while True:
        user_msg = input("You: ").strip()
        if not user_msg:
            continue
        if user_msg.lower() == "/exit":
            break
        if user_msg.lower() == "/reset":
            history = ""
            print("Conversation reset.\n")
            continue
        prompt = f"{history}User: {user_msg}\nAssistant:"
        reply = generate_reply(model, tok, prompt, device)
        print(f"ChakrView: {reply}\n")
        history = f"{prompt} {reply}\n"


if __name__ == "__main__":
    main()
