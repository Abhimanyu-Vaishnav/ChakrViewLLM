"""NR-102 Controlled Copy-Gate Recovery Training Pipeline."""
import argparse
import hashlib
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
sys.path.insert(0, str(ROOT / "experiments" / "nr079"))

from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel
from tokenization_chakrview import load_tokenizer_artifacts


def compute_gate_bce_loss(p_gen: torch.Tensor, gate_targets: torch.Tensor) -> torch.Tensor:
    """Compute BCE loss on valid gate_targets (0.0=copy, 1.0=vocab, -1.0=ignore)."""
    valid_mask = gate_targets >= 0.0
    if not valid_mask.any():
        return torch.tensor(0.0, device=p_gen.device, dtype=p_gen.dtype, requires_grad=True)
    p_valid = p_gen.squeeze(-1)[valid_mask].clamp(1e-6, 1.0 - 1e-6)
    t_valid = gate_targets[valid_mask].to(p_valid.dtype)
    return F.binary_cross_entropy(p_valid, t_valid)


def verify_parent_checkpoint(cfg: dict) -> str:
    ckpt_path = ROOT / cfg["parent_checkpoint"]
    h = hashlib.sha256()
    with ckpt_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != cfg["parent_sha256"]:
        raise RuntimeError(f"Parent checkpoint SHA-256 mismatch: expected {cfg['parent_sha256']}, got {actual}")
    return actual


def encode_record(rec: dict, tok, max_seq_len: int):
    p_ids = [0] + tok.encode(rec["serialized_prompt"])
    t_ids = tok.encode(rec["target_response"]) + [2]
    full = (p_ids + t_ids)[:max_seq_len]
    prompt_len = min(len(p_ids), len(full))
    gate_val = 0.0 if rec.get("gate_mode") == "copy" else 1.0
    return full, prompt_len, gate_val


def collate_batch(items, device):
    max_len = max(len(x[0]) for x in items)
    B = len(items)
    input_ids = torch.zeros((B, max_len), dtype=torch.long, device=device)
    targets = torch.full((B, max_len), -100, dtype=torch.long, device=device)
    gate_targets = torch.full((B, max_len), -1.0, dtype=torch.float32, device=device)

    for i, (full, p_len, g_val) in enumerate(items):
        L = len(full)
        input_ids[i, :L] = torch.tensor(full, dtype=torch.long, device=device)
        if p_len < L:
            targets[i, p_len - 1 : L - 1] = torch.tensor(full[p_len:L], dtype=torch.long, device=device)
            gate_targets[i, p_len - 1 : L - 1] = g_val
    return input_ids, targets, gate_targets


def compute_batch_loss(model, input_ids, targets, gate_targets, gate_weight: float):
    B, T = input_ids.shape
    src_mask = (input_ids != 0) & (input_ids != 1) & (input_ids != 2)
    _ = model.backbone(input_ids)
    hidden = model._last_hidden  # [B, T, H]
    logits = model.backbone.lm_head(hidden) if hasattr(model.backbone, "lm_head") else model.backbone(input_ids)[0]

    # Flatten valid target positions
    valid = targets != -100
    if not valid.any():
        return torch.tensor(0.0, device=input_ids.device, requires_grad=True)

    b_idx, t_idx = valid.nonzero(as_tuple=True)
    dec_h = hidden[b_idx, t_idx]
    v_logits = logits[b_idx, t_idx]
    enc_h = hidden[b_idx]
    s_ids = input_ids[b_idx]
    s_mask = src_mask[b_idx]

    p_final, p_gen, _, _, _ = model.copy_head(dec_h, enc_h, v_logits, s_ids, src_mask=s_mask)
    nll = F.nll_loss(torch.log(p_final.clamp(min=1e-9)), targets[b_idx, t_idx])
    bce = compute_gate_bce_loss(p_gen, gate_targets[b_idx, t_idx])
    return nll + gate_weight * bce


@torch.no_grad()
def eval_val_loss(model, val_items, batch_size: int, device: str, gate_weight: float) -> float:
    model.eval()
    losses = []
    for i in range(0, len(val_items), batch_size):
        inp, tgt, gtgt = collate_batch(val_items[i : i + batch_size], device)
        loss = compute_batch_loss(model, inp, tgt, gtgt, gate_weight)
        losses.append(float(loss.item()))
    model.train()
    return round(sum(losses) / len(losses), 4) if losses else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute-authorized-training", action="store_true")
    args = parser.parse_args()

    cfg = json.loads((ROOT / "experiments" / "nr102" / "config.json").read_text(encoding="utf-8"))
    verify_parent_checkpoint(cfg)

    if not args.execute_authorized_training:
        print("NR102_PREFLIGHT_OK — TRAINING_NOT_LAUNCHED (pass --execute-authorized-training only after explicit user authorization)")
        sys.exit(0)

    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]

    train_recs = [json.loads(l) for l in (ROOT / cfg["dataset_dir"] / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_recs = [json.loads(l) for l in (ROOT / cfg["dataset_dir"] / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_items = [encode_record(r, tok, cfg["max_seq_len"]) for r in train_recs]
    val_items = [encode_record(r, tok, cfg["max_seq_len"]) for r in val_recs]

    model = ChakrCopyAwareModel(Genesis38MConfig()).to(device)
    st = torch.load(str(ROOT / cfg["parent_checkpoint"]), map_location=device, weights_only=True)
    model.load_state_dict(st["model_state_dict"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    ckpt_dir = ROOT / cfg["output_checkpoint_dir"]
    log_dir = ROOT / cfg["output_log_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "NR102_TRAINING_LOG.jsonl"

    best_val = float("inf")
    opt_steps = 0
    t0 = time.time()

    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        random.shuffle(train_items)
        optimizer.zero_grad()
        ep_losses = []

        for step_idx, i in enumerate(range(0, len(train_items), cfg["batch_size"])):
            inp, tgt, gtgt = collate_batch(train_items[i : i + cfg["batch_size"]], device)
            loss = compute_batch_loss(model, inp, tgt, gtgt, cfg["gate_loss_weight"])
            (loss / cfg["grad_accum_steps"]).backward()
            ep_losses.append(float(loss.item()))

            if (step_idx + 1) % cfg["grad_accum_steps"] == 0 or (i + cfg["batch_size"]) >= len(train_items):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                opt_steps += 1

        val_loss = eval_val_loss(model, val_items, cfg["batch_size"], device, cfg["gate_loss_weight"])
        train_loss = round(sum(ep_losses) / len(ep_losses), 4)
        peak_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if device == "cuda" else 0.0

        entry = {
            "epoch": epoch,
            "optimizer_steps": opt_steps,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "peak_vram_mb": peak_vram,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        print(json.dumps(entry))

        if val_loss < best_val:
            best_val = val_loss
            torch.save({"epoch": epoch, "val_loss": val_loss, "model_state_dict": model.state_dict()}, ckpt_dir / "chakr_38m_nr102_best.pt")

    torch.save({"epoch": cfg["max_epochs"], "val_loss": val_loss, "model_state_dict": model.state_dict()}, ckpt_dir / "chakr_38m_nr102_last.pt")
    print(f"NR102_TRAINING_DONE: best_val={best_val} opt_steps={opt_steps}")


if __name__ == "__main__":
    main()
