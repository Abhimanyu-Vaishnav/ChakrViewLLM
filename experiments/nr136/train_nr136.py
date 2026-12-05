"""NR-136 Authorized Copy-Head-Only Recovery Training (1 Run, Max 3 Epochs)."""
import hashlib
import json
import random
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "nr079"))
sys.path.insert(0, str(ROOT / "experiments" / "nr102"))
sys.path.insert(0, str(ROOT / "experiments" / "nr131"))

from corrected_encoder import collate_batch_corrected, encode_record_corrected
from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel
from tokenization_chakrview import load_tokenizer_artifacts
from train_nr102 import compute_batch_loss, eval_val_loss


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parent_path = ROOT / "checkpoints" / "nr097" / "chakr_38m_nr097_best.pt"
    assert sha256_file(parent_path) == "ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f"

    seed = 13601
    random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]

    tr_recs = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr132" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    va_recs = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr132" / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in tr_recs + va_recs:
        r.setdefault("gate_mode", "vocab" if r.get("category") == "abstention" else "copy")

    tr_items = [encode_record_corrected(r, tok, 256) for r in tr_recs]
    va_items = [encode_record_corrected(r, tok, 256) for r in va_recs]

    model = ChakrCopyAwareModel(Genesis38MConfig()).to(device)
    model.load_state_dict(torch.load(str(parent_path), map_location=device, weights_only=True)["model_state_dict"])

    for n, p in model.named_parameters():
        p.requires_grad = "copy_head." in n

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    assert trainable == 525313 and frozen == 37499392

    optimizer = torch.optim.AdamW(model.copy_head.parameters(), lr=2e-5)
    ckpt_dir = ROOT / "checkpoints" / "nr136"
    out_dir = ROOT / "experiments" / "nr136"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    opt_steps = 0
    t0 = time.time()
    logs = []

    for epoch in range(1, 4):
        model.train()
        random.shuffle(tr_items)
        optimizer.zero_grad()
        ep_losses = []
        for step_idx, i in enumerate(range(0, len(tr_items), 4)):
            inp, tgt, gtgt = collate_batch_corrected(tr_items[i : i + 4], device)
            loss = compute_batch_loss(model, inp, tgt, gtgt, 0.25)
            (loss / 4).backward()
            ep_losses.append(float(loss.item()))
            if (step_idx + 1) % 4 == 0 or (i + 4) >= len(tr_items):
                torch.nn.utils.clip_grad_norm_(model.copy_head.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                opt_steps += 1

        val_loss = eval_val_loss(model, va_items, 4, device, 0.25)
        entry = {
            "epoch": epoch,
            "optimizer_steps": opt_steps,
            "train_loss": round(sum(ep_losses) / len(ep_losses), 4),
            "val_loss": val_loss,
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if device == "cuda" else 0.0,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        logs.append(entry)
        print(json.dumps(entry))
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"epoch": epoch, "val_loss": val_loss, "model_state_dict": model.state_dict()}, ckpt_dir / "chakr_38m_nr136_best.pt")

    (out_dir / "training_log.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")
    print(f"NR136_TRAINING_DONE: best_val={best_val} opt_steps={opt_steps}")


if __name__ == "__main__":
    main()
