"""NR-072 Phase 5: Controlled Multi-Turn & Long-Context Training for v0.2.0."""
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"))
from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts

RELEASE_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"


def encode_dataset(path: Path, tokenizer, max_len=384, limit=None, oversample_mt=1):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            if not line.strip():
                continue
            d = json.loads(line)
            ids, lbls = [0], [-100]
            for t in d["turns"]:
                if t["role"] == "user":
                    ut = tokenizer.encode(f"User: {t['content']}\nAssistant: ")
                    ids.extend(ut)
                    lbls.extend([-100] * len(ut))
                else:
                    at = tokenizer.encode(t["content"]) + [1]
                    ids.extend(at)
                    lbls.extend(at)
            ids = (ids[:max_len] + [2] * max_len)[:max_len]
            lbls = (lbls[:max_len] + [-100] * max_len)[:max_len]
            if any(l != -100 for l in lbls[1:]):
                reps = oversample_mt if d.get("is_multiturn") else 1
                for _ in range(reps):
                    items.append((ids, lbls))
    return items


def causal_loss(logits, labels):
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )


def main():
    torch.manual_seed(42)
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, _ = load_tokenizer_artifacts(str(RELEASE_DIR / "vocab_4096"))

    cfg = Genesis38MConfig(max_seq_len=512)
    model = ChakrGenesis38M(cfg).to(device)
    base_ckpt = PROJECT_ROOT / "release" / "chakrview-conversational-alpha" / "chakr_38m_nr071_alpha.pt"
    ckpt = torch.load(base_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)

    train_items = encode_dataset(PROJECT_ROOT / "data" / "sft" / "nr072_multiturn" / "splits" / "nr072_train.jsonl", tokenizer, max_len=384, limit=2500, oversample_mt=4)
    random.shuffle(train_items)
    val_items = encode_dataset(PROJECT_ROOT / "data" / "sft" / "nr072_multiturn" / "splits" / "nr072_val.jsonl", tokenizer, max_len=384, limit=120)

    def eval_val():
        model.eval()
        ls = []
        with torch.no_grad():
            for i in range(0, len(val_items), 4):
                batch = val_items[i:i + 4]
                bx = torch.tensor([b[0] for b in batch], dtype=torch.long, device=device)
                by = torch.tensor([b[1] for b in batch], dtype=torch.long, device=device)
                l = causal_loss(model(bx)[0], by)
                if torch.isfinite(l):
                    ls.append(float(l.item()))
        model.train()
        return round(sum(ls) / max(1, len(ls)), 4)

    total_steps = 800
    batch_size = 4
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    best_val = eval_val()
    val_history = [{"step": 0, "val_loss": best_val}]
    print(f"Step 0 | val_loss={best_val}")

    out_ckpt = RELEASE_DIR / "chakr_38m_nr072_v020.pt"
    torch.save({"model_state_dict": model.state_dict(), "step": 0, "val_loss": best_val}, out_ckpt)

    t0 = time.time()
    for step in range(1, total_steps + 1):
        lr = 3e-6 + 0.5 * (3e-5 - 3e-6) * (1 + math.cos(math.pi * step / total_steps))
        for pg in opt.param_groups:
            pg["lr"] = lr

        batch = [train_items[(step * batch_size + j) % len(train_items)] for j in range(batch_size)]
        bx = torch.tensor([b[0] for b in batch], dtype=torch.long, device=device)
        by = torch.tensor([b[1] for b in batch], dtype=torch.long, device=device)
        loss = causal_loss(model(bx)[0], by)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()

        if step % 200 == 0:
            v = eval_val()
            val_history.append({"step": step, "val_loss": v})
            print(f"Step {step} | train_loss={loss.item():.4f} | val_loss={v}")
            if v < best_val:
                best_val = v
                torch.save({"model_state_dict": model.state_dict(), "step": step, "val_loss": v}, out_ckpt)

    dt = time.time() - t0
    ckpt_sha = hashlib.sha256(out_ckpt.read_bytes()).hexdigest()
    report = {
        "mission": "NR-072",
        "model_class": "ChakrGenesis38M",
        "params": sum(p.numel() for p in model.parameters()),
        "steps": total_steps,
        "batch_size": batch_size,
        "seq_len": 384,
        "duration_sec": round(dt, 2),
        "best_val_loss": best_val,
        "val_history": val_history,
        "release_checkpoint": str(out_ckpt),
        "release_checkpoint_sha256": ckpt_sha,
    }
    (PROJECT_ROOT / "reports" / "nr072" / "NR072_TRAINING_METRICS.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Training Complete in {dt:.1f}s | best_val={best_val} | sha256={ckpt_sha[:16]}...")


if __name__ == "__main__":
    main()
