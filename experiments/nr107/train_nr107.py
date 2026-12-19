"""NR-107 Balanced Copy, Correction & Abstention Recovery Training (Stage B Authorized)."""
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
    valid_mask = gate_targets >= 0.0
    if not valid_mask.any():
        return torch.tensor(0.0, device=p_gen.device, dtype=p_gen.dtype, requires_grad=True)
    p_valid = p_gen.squeeze(-1)[valid_mask].clamp(1e-6, 1.0 - 1e-6)
    t_valid = gate_targets[valid_mask].to(p_valid.dtype)
    return F.binary_cross_entropy(p_valid, t_valid)


def compute_superseded_pointer_loss(copy_attn: torch.Tensor, superseded_mask: torch.Tensor) -> torch.Tensor:
    if not superseded_mask.any():
        return torch.tensor(0.0, device=copy_attn.device, dtype=copy_attn.dtype)
    sup_mass = (copy_attn * superseded_mask.to(copy_attn.dtype)).sum(dim=-1)
    return sup_mass.mean()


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


def find_subsequence_mask(seq: list, sub: list) -> list:
    mask = [False] * len(seq)
    if not sub or len(sub) > len(seq):
        return mask
    for i in range(len(seq) - len(sub) + 1):
        if seq[i : i + len(sub)] == sub:
            for j in range(i, i + len(sub)):
                mask[j] = True
    return mask


def encode_record(rec: dict, tok, max_seq_len: int):
    p_ids = [0] + tok.encode(rec["serialized_prompt"])
    t_ids = tok.encode(rec["target_response"]) + [2]
    full = (p_ids + t_ids)[:max_seq_len]
    prompt_len = min(len(p_ids), len(full))
    gate_val = 0.0 if rec.get("gate_mode") == "copy" else 1.0
    sup_ids = tok.encode(rec["superseded_id"]) if rec.get("superseded_id") else []
    sup_mask = find_subsequence_mask(full, sup_ids)
    return full, prompt_len, gate_val, sup_mask


def collate_batch(items, device):
    max_len = max(len(x[0]) for x in items)
    B = len(items)
    input_ids = torch.zeros((B, max_len), dtype=torch.long, device=device)
    targets = torch.full((B, max_len), -100, dtype=torch.long, device=device)
    gate_targets = torch.full((B, max_len), -1.0, dtype=torch.float32, device=device)
    sup_masks = torch.zeros((B, max_len), dtype=torch.bool, device=device)

    for i, (full, p_len, g_val, smask) in enumerate(items):
        L = len(full)
        input_ids[i, :L] = torch.tensor(full, dtype=torch.long, device=device)
        sup_masks[i, :L] = torch.tensor(smask, dtype=torch.bool, device=device)
        if p_len < L:
            targets[i, p_len - 1 : L - 1] = torch.tensor(full[p_len:L], dtype=torch.long, device=device)
            gate_targets[i, p_len - 1 : L - 1] = g_val
            if full[L - 1] == 2:
                gate_targets[i, L - 2] = 1.0
    return input_ids, targets, gate_targets, sup_masks


def compute_batch_loss(model, input_ids, targets, gate_targets, sup_masks, gate_w: float, sup_w: float):
    src_mask = (input_ids != 0) & (input_ids != 1) & (input_ids != 2)
    with torch.no_grad():
        out = model.backbone(input_ids)
        hidden = model._last_hidden.detach()
        logits = (out[0] if isinstance(out, tuple) else out).detach()

    valid = targets != -100
    if not valid.any():
        return torch.tensor(0.0, device=input_ids.device, requires_grad=True), 0.0, 0.0

    b_idx, t_idx = valid.nonzero(as_tuple=True)
    p_final, p_gen, copy_attn, _, _ = model.copy_head(
        hidden[b_idx, t_idx], hidden[b_idx], logits[b_idx, t_idx], input_ids[b_idx], src_mask=src_mask[b_idx]
    )
    nll = F.nll_loss(torch.log(p_final.clamp(min=1e-9)), targets[b_idx, t_idx])
    bce = compute_gate_bce_loss(p_gen, gate_targets[b_idx, t_idx])
    sup = compute_superseded_pointer_loss(copy_attn, sup_masks[b_idx])
    total = nll + gate_w * bce + sup_w * sup
    return total, float(bce.item()), float(sup.item())


@torch.no_grad()
def eval_val_loss(model, val_items, batch_size: int, device: str, gate_w: float, sup_w: float) -> float:
    model.eval()
    losses = []
    for i in range(0, len(val_items), batch_size):
        inp, tgt, gtgt, sm = collate_batch(val_items[i : i + batch_size], device)
        loss, _, _ = compute_batch_loss(model, inp, tgt, gtgt, sm, gate_w, sup_w)
        losses.append(float(loss.item()))
    model.train()
    return round(sum(losses) / len(losses), 4) if losses else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute-authorized-training", action="store_true")
    args = parser.parse_args()

    cfg = json.loads((ROOT / "experiments" / "nr107" / "config.json").read_text(encoding="utf-8"))
    verify_parent_checkpoint(cfg)
    if not args.execute_authorized_training:
        print("NR107_STAGE_A_PREFLIGHT_OK — TRAINING_NOT_LAUNCHED")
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

    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.copy_head.parameters():
        p.requires_grad = True

    optimizer = torch.optim.AdamW(model.copy_head.parameters(), lr=cfg["learning_rate"])
    ckpt_dir = ROOT / cfg["output_checkpoint_dir"]
    log_dir = ROOT / cfg["output_log_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "NR107_TRAINING_LOG.jsonl"

    best_val = float("inf")
    opt_steps = 0
    t0 = time.time()

    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        random.shuffle(train_items)
        optimizer.zero_grad()
        ep_losses, ep_bce, ep_sup = [], [], []

        for step_idx, i in enumerate(range(0, len(train_items), cfg["batch_size"])):
            inp, tgt, gtgt, sm = collate_batch(train_items[i : i + cfg["batch_size"]], device)
            loss, bce_v, sup_v = compute_batch_loss(model, inp, tgt, gtgt, sm, cfg["gate_loss_weight"], cfg["superseded_loss_weight"])
            (loss / cfg["grad_accum_steps"]).backward()
            ep_losses.append(float(loss.item()))
            ep_bce.append(bce_v)
            ep_sup.append(sup_v)

            if (step_idx + 1) % cfg["grad_accum_steps"] == 0 or (i + cfg["batch_size"]) >= len(train_items):
                torch.nn.utils.clip_grad_norm_(model.copy_head.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                opt_steps += 1

        val_loss = eval_val_loss(model, val_items, cfg["batch_size"], device, cfg["gate_loss_weight"], cfg["superseded_loss_weight"])
        entry = {
            "epoch": epoch,
            "optimizer_steps": opt_steps,
            "train_loss": round(sum(ep_losses) / len(ep_losses), 4),
            "gate_loss": round(sum(ep_bce) / len(ep_bce), 4),
            "superseded_loss": round(sum(ep_sup) / len(ep_sup), 4),
            "val_loss": val_loss,
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if device == "cuda" else 0.0,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        print(json.dumps(entry))

        if val_loss < best_val:
            best_val = val_loss
            torch.save({"epoch": epoch, "val_loss": val_loss, "model_state_dict": model.state_dict()}, ckpt_dir / "chakr_38m_nr107_best.pt")

    torch.save({"epoch": cfg["max_epochs"], "val_loss": val_loss, "model_state_dict": model.state_dict()}, ckpt_dir / "chakr_38m_nr107_last.pt")
    print(f"NR107_TRAINING_DONE: best_val={best_val} opt_steps={opt_steps}")


if __name__ == "__main__":
    main()
