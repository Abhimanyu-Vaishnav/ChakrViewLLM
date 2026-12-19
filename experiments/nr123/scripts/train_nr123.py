"""NR-123 Authorized Controlled Backbone Fine-Tuning (1 Run, Max 3 Epochs)."""
import hashlib
import json
import random
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "nr079"))
sys.path.insert(0, str(ROOT / "experiments" / "nr102"))

from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel
from tokenization_chakrview import load_tokenizer_artifacts
from train_nr102 import collate_batch, compute_batch_loss, encode_record, eval_val_loss


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    cfg = json.loads((ROOT / "experiments" / "nr123" / "optimizer_configuration.json").read_text(encoding="utf-8"))
    parent_path = ROOT / "checkpoints" / "nr097" / "chakr_38m_nr097_best.pt"
    assert sha256_file(parent_path) == "ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f"

    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]

    tr_recs = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr123" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    va_recs = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr123" / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in tr_recs + va_recs:
        r.setdefault("gate_mode", "vocab" if r.get("category") == "abstention" else "copy")

    tr_items = [encode_record(r, tok, 256) for r in tr_recs]
    va_items = [encode_record(r, tok, 256) for r in va_recs]

    model = ChakrCopyAwareModel(Genesis38MConfig()).to(device)
    model.load_state_dict(torch.load(str(parent_path), map_location=device, weights_only=True)["model_state_dict"])

    top2_params, copy_params = [], []
    for name, p in model.named_parameters():
        if ("backbone.layers.10." in name) or ("backbone.layers.11." in name):
            p.requires_grad = True
            top2_params.append(p)
        elif "copy_head." in name:
            p.requires_grad = True
            copy_params.append(p)
        else:
            p.requires_grad = False

    optimizer = torch.optim.AdamW([
        {"params": top2_params, "lr": cfg["top2_layers_lr"]},
        {"params": copy_params, "lr": cfg["copy_head_lr"]},
    ])

    ckpt_dir = ROOT / "checkpoints" / "nr123"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    opt_steps = 0
    t0 = time.time()
    logs = []

    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        random.shuffle(tr_items)
        optimizer.zero_grad()
        ep_losses = []
        for step_idx, i in enumerate(range(0, len(tr_items), cfg["batch_size"])):
            inp, tgt, gtgt = collate_batch(tr_items[i : i + cfg["batch_size"]], device)
            loss = compute_batch_loss(model, inp, tgt, gtgt, 0.25)
            (loss / cfg["grad_accum_steps"]).backward()
            ep_losses.append(float(loss.item()))
            if (step_idx + 1) % cfg["grad_accum_steps"] == 0 or (i + cfg["batch_size"]) >= len(tr_items):
                torch.nn.utils.clip_grad_norm_(top2_params + copy_params, cfg["grad_clip"])
                optimizer.step()
                optimizer.zero_grad()
                opt_steps += 1

        val_loss = eval_val_loss(model, va_items, cfg["batch_size"], device, 0.25)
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
            torch.save({"epoch": epoch, "val_loss": val_loss, "model_state_dict": model.state_dict()}, ckpt_dir / "chakr_38m_nr123_best.pt")

    (ROOT / "experiments" / "nr123" / "training_log.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")
    print(f"NR123_TRAINING_DONE: best_val={best_val} opt_steps={opt_steps}")


if __name__ == "__main__":
    main()
