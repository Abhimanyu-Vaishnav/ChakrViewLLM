"""NR-118 Controlled Abstention Supervision Training (1 Run, Max 3 Epochs)."""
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
sys.path.insert(0, str(ROOT / "experiments" / "nr110"))
sys.path.insert(0, str(ROOT / "experiments" / "nr111"))
sys.path.insert(0, str(ROOT / "experiments" / "nr117"))

from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel
from prepare_nr117 import encode_record_nr117
from relevance_gate import ExperimentalRelevanceGate
from tokenization_chakrview import load_tokenizer_artifacts
from train_nr111 import collate_batch, compute_batch_loss, eval_val_loss, sha256_file


def main():
    cfg = json.loads((ROOT / "experiments" / "nr117" / "training_config.json").read_text(encoding="utf-8"))
    parent_path = ROOT / cfg["parent_checkpoint"]
    assert sha256_file(parent_path) == cfg["parent_sha256"], "Parent SHA-256 mismatch!"

    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]

    train_recs = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr117" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_recs = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr117" / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_items = [encode_record_nr117(r, tok, cfg["max_seq_len"]) for r in train_recs]
    val_items = [encode_record_nr117(r, tok, cfg["max_seq_len"]) for r in val_recs]

    model = ChakrCopyAwareModel(Genesis38MConfig()).to(device)
    st = torch.load(str(parent_path), map_location=device, weights_only=True)
    model.load_state_dict(st["model_state_dict"])
    rel_gate = ExperimentalRelevanceGate(hidden_size=512).to(device)
    rel_gate.load_state_dict(st["relevance_gate_state_dict"])

    for p in model.parameters():
        p.requires_grad = False
    for p in model.copy_head.gate_proj.parameters():
        p.requires_grad = True
    for p in rel_gate.parameters():
        p.requires_grad = True

    trainable_params = list(model.copy_head.gate_proj.parameters()) + list(rel_gate.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg["learning_rate"])

    ckpt_dir = ROOT / "checkpoints" / "nr118"
    out_dir = ROOT / "experiments" / "nr118"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    opt_steps = 0
    t0 = time.time()
    logs = []

    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        rel_gate.train()
        random.shuffle(train_items)
        optimizer.zero_grad()
        ep_losses, ep_gate, ep_pos, ep_neg = [], [], [], []

        for step_idx, i in enumerate(range(0, len(train_items), cfg["batch_size"])):
            inp, tgt, gtgt, rtgt = collate_batch(train_items[i : i + cfg["batch_size"]], device)
            loss, g_v, p_v, n_v = compute_batch_loss(
                model, rel_gate, inp, tgt, gtgt, rtgt, cfg["relevance_loss_weight"], cfg["gate_loss_weight"]
            )
            (loss / cfg["grad_accum_steps"]).backward()
            ep_losses.append(float(loss.item()))
            ep_gate.append(g_v)
            ep_pos.append(p_v)
            ep_neg.append(n_v)

            if (step_idx + 1) % cfg["grad_accum_steps"] == 0 or (i + cfg["batch_size"]) >= len(train_items):
                torch.nn.utils.clip_grad_norm_(trainable_params, cfg["grad_clip"])
                optimizer.step()
                optimizer.zero_grad()
                opt_steps += 1

        val_loss = eval_val_loss(
            model, rel_gate, val_items, cfg["batch_size"], device, cfg["relevance_loss_weight"], cfg["gate_loss_weight"]
        )
        entry = {
            "epoch": epoch,
            "optimizer_steps": opt_steps,
            "train_loss": round(sum(ep_losses) / len(ep_losses), 4),
            "gate_loss": round(sum(ep_gate) / len(ep_gate), 4),
            "rel_pos_loss": round(sum(ep_pos) / len(ep_pos), 4),
            "rel_neg_loss": round(sum(ep_neg) / len(ep_neg), 4),
            "val_loss": val_loss,
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if device == "cuda" else 0.0,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        logs.append(entry)
        print(json.dumps(entry))

        ep_ckpt = ckpt_dir / f"chakr_38m_nr118_ep{epoch}.pt"
        torch.save({"epoch": epoch, "val_loss": val_loss, "model_state_dict": model.state_dict(), "relevance_gate_state_dict": rel_gate.state_dict()}, ep_ckpt)
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"epoch": epoch, "val_loss": val_loss, "model_state_dict": model.state_dict(), "relevance_gate_state_dict": rel_gate.state_dict()}, ckpt_dir / "chakr_38m_nr118_best.pt")

    (out_dir / "training_log.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")
    (out_dir / "epoch_metrics.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")
    (out_dir / "hardware_metrics.json").write_text(json.dumps({"device": device, "peak_vram_mb": logs[-1]["peak_vram_mb"], "elapsed_sec": logs[-1]["elapsed_sec"]}, indent=2), encoding="utf-8")
    print(f"NR118_TRAINING_DONE: best_val={best_val} opt_steps={opt_steps}")


if __name__ == "__main__":
    main()
