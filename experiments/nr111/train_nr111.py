"""NR-111 Authorized Relevance-Aware Training (1 Run, Max 3 Epochs)."""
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
sys.path.insert(0, str(ROOT / "experiments" / "nr110"))

from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel
from relevance_gate import ExperimentalRelevanceGate, compute_relevance_loss
from tokenization_chakrview import load_tokenizer_artifacts


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_gate_bce_loss(p_gen: torch.Tensor, gate_targets: torch.Tensor) -> torch.Tensor:
    valid_mask = gate_targets >= 0.0
    if not valid_mask.any():
        return torch.tensor(0.0, device=p_gen.device, dtype=p_gen.dtype, requires_grad=True)
    p_valid = p_gen.squeeze(-1)[valid_mask].clamp(1e-6, 1.0 - 1e-6)
    t_valid = gate_targets[valid_mask].to(p_valid.dtype)
    return F.binary_cross_entropy(p_valid, t_valid)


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

    rel_target = [-1.0] * len(full)
    if rec.get("gate_mode") == "copy":
        rep_ids = tok.encode(rec["target_response"])
        for j, m in enumerate(find_subsequence_mask(full[:prompt_len], rep_ids)):
            if m:
                rel_target[j] = 1.0
    if rec.get("superseded_id"):
        sup_ids = tok.encode(rec["superseded_id"])
        for j, m in enumerate(find_subsequence_mask(full[:prompt_len], sup_ids)):
            if m:
                rel_target[j] = 0.0
    return full, prompt_len, gate_val, rel_target


def collate_batch(items, device):
    max_len = max(len(x[0]) for x in items)
    B = len(items)
    input_ids = torch.zeros((B, max_len), dtype=torch.long, device=device)
    targets = torch.full((B, max_len), -100, dtype=torch.long, device=device)
    gate_targets = torch.full((B, max_len), -1.0, dtype=torch.float32, device=device)
    rel_targets = torch.full((B, max_len), -1.0, dtype=torch.float32, device=device)

    for i, (full, p_len, g_val, r_tgt) in enumerate(items):
        L = len(full)
        input_ids[i, :L] = torch.tensor(full, dtype=torch.long, device=device)
        rel_targets[i, :L] = torch.tensor(r_tgt, dtype=torch.float32, device=device)
        if p_len < L:
            targets[i, p_len - 1 : L - 1] = torch.tensor(full[p_len:L], dtype=torch.long, device=device)
            gate_targets[i, p_len - 1 : L - 1] = g_val
            if full[L - 1] == 2:
                gate_targets[i, L - 2] = 1.0
    return input_ids, targets, gate_targets, rel_targets


def compute_batch_loss(model, rel_gate, input_ids, targets, gate_targets, rel_targets, rel_w: float, gate_w: float):
    src_mask = (input_ids != 0) & (input_ids != 1) & (input_ids != 2)
    with torch.no_grad():
        out = model.backbone(input_ids)
        hidden = model._last_hidden.detach()
        logits = (out[0] if isinstance(out, tuple) else out).detach()

    valid = targets != -100
    if not valid.any():
        return torch.tensor(0.0, device=input_ids.device, requires_grad=True), 0.0, 0.0, 0.0

    b_idx, t_idx = valid.nonzero(as_tuple=True)
    dec_h = hidden[b_idx, t_idx]
    enc_h = hidden[b_idx]
    v_logits = logits[b_idx, t_idx]
    s_ids = input_ids[b_idx]
    s_mask = src_mask[b_idx]

    p_final, p_gen, copy_attn, p_vocab, _ = model.copy_head(dec_h, enc_h, v_logits, s_ids, src_mask=s_mask)
    rel_prob, norm_attn = rel_gate(dec_h, enc_h, copy_attn, src_mask=s_mask)

    p_copy_rel = torch.zeros_like(p_vocab)
    p_copy_rel.scatter_add_(1, s_ids.clamp(0, p_vocab.shape[-1] - 1), norm_attn)
    p_mix = p_gen * p_vocab + (1.0 - p_gen) * p_copy_rel

    nll = F.nll_loss(torch.log(p_mix.clamp(min=1e-9)), targets[b_idx, t_idx])
    bce_gate = compute_gate_bce_loss(p_gen, gate_targets[b_idx, t_idx])
    bce_rel, pos_l, neg_l = compute_relevance_loss(rel_prob, rel_targets[b_idx])
    total = nll + gate_w * bce_gate + rel_w * bce_rel
    return total, float(bce_gate.item()), pos_l, neg_l


@torch.no_grad()
def eval_val_loss(model, rel_gate, val_items, batch_size: int, device: str, rel_w: float, gate_w: float) -> float:
    model.eval()
    rel_gate.eval()
    losses = []
    for i in range(0, len(val_items), batch_size):
        inp, tgt, gtgt, rtgt = collate_batch(val_items[i : i + batch_size], device)
        loss, _, _, _ = compute_batch_loss(model, rel_gate, inp, tgt, gtgt, rtgt, rel_w, gate_w)
        losses.append(float(loss.item()))
    model.train()
    rel_gate.train()
    return round(sum(losses) / len(losses), 4) if losses else 0.0


def main():
    cfg = json.loads((ROOT / "experiments" / "nr111" / "config.json").read_text(encoding="utf-8"))
    parent_path = ROOT / cfg["parent_checkpoint"]
    assert sha256_file(parent_path) == cfg["parent_sha256"], "Parent SHA-256 mismatch!"

    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]

    train_recs = [json.loads(l) for l in (ROOT / cfg["dataset_dir"] / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_recs = [json.loads(l) for l in (ROOT / cfg["dataset_dir"] / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_items = [encode_record(r, tok, cfg["max_seq_len"]) for r in train_recs]
    val_items = [encode_record(r, tok, cfg["max_seq_len"]) for r in val_recs]

    model = ChakrCopyAwareModel(Genesis38MConfig()).to(device)
    model.load_state_dict(torch.load(str(parent_path), map_location=device, weights_only=True)["model_state_dict"])
    rel_gate = ExperimentalRelevanceGate(hidden_size=512).to(device)

    for p in model.parameters():
        p.requires_grad = False
    for p in model.copy_head.gate_proj.parameters():
        p.requires_grad = True
    for p in rel_gate.parameters():
        p.requires_grad = True

    trainable_params = list(model.copy_head.gate_proj.parameters()) + list(rel_gate.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg["learning_rate"])

    ckpt_dir = ROOT / "checkpoints" / "nr111"
    log_dir = ROOT / "logs" / "nr111"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "NR111_TRAINING_LOG.jsonl"

    best_val = float("inf")
    opt_steps = 0
    t0 = time.time()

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
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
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
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        print(json.dumps(entry))

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {"epoch": epoch, "val_loss": val_loss, "model_state_dict": model.state_dict(), "relevance_gate_state_dict": rel_gate.state_dict()},
                ckpt_dir / "chakr_38m_nr111_best.pt",
            )

    torch.save(
        {"epoch": cfg["max_epochs"], "val_loss": val_loss, "model_state_dict": model.state_dict(), "relevance_gate_state_dict": rel_gate.state_dict()},
        ckpt_dir / "chakr_38m_nr111_last.pt",
    )
    print(f"NR111_TRAINING_DONE: best_val={best_val} opt_steps={opt_steps}")


if __name__ == "__main__":
    main()
