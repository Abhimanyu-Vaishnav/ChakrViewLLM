"""NR-089 Controlled Training Engine (Phase E.2 Implementation)."""
import hashlib
import json
import math
import random
import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr079"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr081"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from modeling_chakrgenesis import Genesis38MConfig
from tokenization_chakrview import load_tokenizer_artifacts
from nr079_model import ChakrCopyAwareModel
from copy_supervision import compute_copy_gate_and_attention_loss
from nr089_config import NR089_CONFIG


def encode_records(recs, tok, max_len=256, eos_id=1, pad_id=2):
    items = []
    for r in recs:
        p = [0] + tok.encode(r["serialized_prompt"])
        t = tok.encode(" " + r["target_response"]) + [eos_id]
        seq = (p + t)[:max_len]
        lbl = ([-100] * len(p) + t)[:max_len]
        src = p[:max_len]
        pad_seq = max_len - len(seq)
        pad_src = max_len - len(src)
        items.append((
            seq + [pad_id] * pad_seq,
            lbl + [-100] * pad_seq,
            src + [pad_id] * pad_src,
            [1 if (x != 0 and x != pad_id) else 0 for x in src] + [0] * pad_src,
            r.get("category") == "abstention",
        ))
    return items


def evaluate_validation(model, items, device, lambda_gate=0.5, lambda_attn=0.5):
    model.eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(items), 2):
            b = items[i:i + 2]
            x = torch.tensor([z[0] for z in b], dtype=torch.long, device=device)
            y = torch.tensor([z[1] for z in b], dtype=torch.long, device=device)
            s = torch.tensor([z[2] for z in b], dtype=torch.long, device=device)
            m = torch.tensor([z[3] for z in b], dtype=torch.bool, device=device)
            ab = torch.tensor([z[4] for z in b], dtype=torch.bool, device=device)
            pf, pg, ca = model(x, s, m)
            loss, _ = compute_copy_gate_and_attention_loss(pf, pg, ca, y, s, m, is_abstention=ab, lambda_gate=lambda_gate, lambda_attn=lambda_attn)
            tot += float(loss.item()) * len(b)
            cnt += len(b)
    return round(tot / max(1, cnt), 4)


def run_training(cfg_dict=None):
    cfg_d = cfg_dict or NR089_CONFIG
    torch.manual_seed(cfg_d["seed"])
    random.seed(cfg_d["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]

    model = ChakrCopyAwareModel(Genesis38MConfig()).to(device)
    init_path = PROJECT_ROOT / cfg_d["init_ckpt"]
    model.load_state_dict(torch.load(str(init_path), map_location=device, weights_only=True)["model_state_dict"])

    tr_recs = [json.loads(l) for l in (PROJECT_ROOT / cfg_d["train_data"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    va_recs = [json.loads(l) for l in (PROJECT_ROOT / cfg_d["val_data"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    tr_items = encode_records(tr_recs, tok)
    va_items = encode_records(va_recs, tok)

    ckpt_dir = PROJECT_ROOT / cfg_d["ckpt_dir"]
    log_dir = PROJECT_ROOT / cfg_d["log_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg_d["lr"], weight_decay=cfg_d["weight_decay"])
    micro_bs, grad_accum, max_epochs = cfg_d["micro_batch_size"], cfg_d["grad_accum"], cfg_d["max_epochs"]
    total_steps = math.ceil(len(tr_items) / (micro_bs * grad_accum)) * max_epochs
    warmup_steps = max(1, int(0.1 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: float(s + 1) / float(warmup_steps) if s < warmup_steps else max(0.1, 0.5 * (1.0 + math.cos(math.pi * float(s - warmup_steps) / float(max(1, total_steps - warmup_steps))))))

    run_name = cfg_d.get("run_name", "nr089")
    best_val, bad, updates = float("inf"), 0, 0
    best_ckpt = ckpt_dir / f"chakr_38m_{run_name}_best.pt"
    last_ckpt = ckpt_dir / f"chakr_38m_{run_name}_last.pt"
    log_lines = []

    try:
        for ep in range(1, max_epochs + 1):
            model.train()
            random.shuffle(tr_items)
            opt.zero_grad(set_to_none=True)
            ep_loss, ep_steps = 0.0, 0
            num_batches = math.ceil(len(tr_items) / micro_bs)
            for b_idx in range(num_batches):
                b = tr_items[b_idx * micro_bs:(b_idx + 1) * micro_bs]
                x = torch.tensor([z[0] for z in b], dtype=torch.long, device=device)
                y = torch.tensor([z[1] for z in b], dtype=torch.long, device=device)
                s = torch.tensor([z[2] for z in b], dtype=torch.long, device=device)
                m = torch.tensor([z[3] for z in b], dtype=torch.bool, device=device)
                ab = torch.tensor([z[4] for z in b], dtype=torch.bool, device=device)
                pf, pg, ca = model(x, s, m)
                loss, info = compute_copy_gate_and_attention_loss(
                    pf, pg, ca, y, s, m, is_abstention=ab,
                    lambda_gate=cfg_d["lambda_gate"], lambda_attn=cfg_d["lambda_attn"],
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at ep {ep} batch {b_idx}")
                rem = num_batches - (b_idx - (b_idx % grad_accum))
                denom = min(grad_accum, rem)
                (loss / denom).backward()
                ep_loss += float(loss.item())
                ep_steps += 1
                if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == num_batches:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg_d["grad_clip"])
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    updates += 1

            vl = evaluate_validation(model, va_items, device, cfg_d["lambda_gate"], cfg_d["lambda_attn"])
            tl = round(ep_loss / max(1, ep_steps), 4)
            log_lines.append(json.dumps({"epoch": ep, "train_loss": tl, "val_loss": vl, "updates": updates}))
            state_bundle = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "scheduler_state_dict": sched.state_dict(),
                "epoch": ep, "val_loss": vl,
                "rng_python": random.getstate(), "rng_torch": torch.get_rng_state(),
            }
            torch.save(state_bundle, str(last_ckpt))
            torch.save(state_bundle, str(ckpt_dir / f"chakr_38m_{run_name}_ep{ep}.pt"))
            if vl < best_val:
                best_val, bad = vl, 0
                torch.save(state_bundle, str(best_ckpt))
            else:
                bad += 1
                if bad >= 2:
                    break
    except KeyboardInterrupt:
        torch.save({"model_state_dict": model.state_dict(), "updates": updates}, str(ckpt_dir / f"chakr_38m_{run_name}_interrupted.pt"))
        raise
    finally:
        (log_dir / f"{run_name.upper()}_TRAINING_LOG.jsonl").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    print("NR-089 training engine ready. Invoke run_training() only after explicit authorization.")
