"""ChakrView v1.1 Conversational SFT Training (5 Epochs, Independent 38M)."""
import json
import random
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))

from modeling_chakrgenesis import ChakrGenesis38M, Genesis38MConfig
from tokenization_chakrview import load_tokenizer_artifacts


def encode_item(rec: dict, tok, max_len: int = 256):
    p_ids = [0] + tok.encode(rec["prompt"])
    t_ids = tok.encode(" " + rec["target"]) + [2]
    full = (p_ids + t_ids)[:max_len]
    return full, min(len(p_ids), len(full))


def collate(items, device: str):
    ml = max(len(x[0]) for x in items)
    B = len(items)
    inp = torch.zeros((B, ml), dtype=torch.long, device=device)
    tgt = torch.full((B, ml), -100, dtype=torch.long, device=device)
    for i, (full, plen) in enumerate(items):
        L = len(full)
        inp[i, :L] = torch.tensor(full, dtype=torch.long, device=device)
        if plen < L:
            tgt[i, plen - 1 : L - 1] = torch.tensor(full[plen:L], dtype=torch.long, device=device)
    return inp, tgt


def main():
    random.seed(11001)
    torch.manual_seed(11001)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]

    tr = [encode_item(json.loads(l), tok) for l in (ROOT / "data" / "sft" / "v1_1" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    va = [encode_item(json.loads(l), tok) for l in (ROOT / "data" / "sft" / "v1_1" / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    model = ChakrGenesis38M(Genesis38MConfig()).to(device)
    st = torch.load(str(ROOT / "checkpoints" / "v1_0" / "chakr_38m_v1_0_best.pt"), map_location=device, weights_only=True)["model_state_dict"]
    model.load_state_dict(st, strict=True)

    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
    ckpt_dir = ROOT / "checkpoints" / "v1_1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    t0 = time.time()
    for ep in range(1, 6):
        model.train()
        random.shuffle(tr)
        opt.zero_grad()
        losses = []
        for idx, i in enumerate(range(0, len(tr), 8)):
            inp, tgt = collate(tr[i : i + 8], device)
            out = model(inp)
            logits = out[0] if isinstance(out, tuple) else out
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), tgt.view(-1), ignore_index=-100)
            (loss / 2).backward()
            losses.append(float(loss.item()))
            if (idx + 1) % 2 == 0 or (i + 8) >= len(tr):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()

        model.eval()
        vlosses = []
        with torch.no_grad():
            for i in range(0, len(va), 8):
                inp, tgt = collate(va[i : i + 8], device)
                out = model(inp)
                logits = out[0] if isinstance(out, tuple) else out
                vlosses.append(float(F.cross_entropy(logits.view(-1, logits.size(-1)), tgt.view(-1), ignore_index=-100).item()))
        vloss = round(sum(vlosses) / len(vlosses), 4)
        print(json.dumps({"epoch": ep, "train_loss": round(sum(losses) / len(losses), 4), "val_loss": vloss, "elapsed_sec": round(time.time() - t0, 2)}))
        if vloss < best_val:
            best_val = vloss
            torch.save({"epoch": ep, "val_loss": vloss, "model_state_dict": model.state_dict()}, ckpt_dir / "chakr_38m_v1_1_best.pt")


if __name__ == "__main__":
    main()
