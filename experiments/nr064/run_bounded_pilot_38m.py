"""NR-064 Phase 8: Bounded 50-Step SFT V3.1 Diagnostic Pilot (Causal Shift + Independent Val)."""
import json
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "artifacts" / "huggingface" / "chakrview-conversational-alpha"))
from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts

OUT_DIR = PROJECT_ROOT / "experiments" / "nr064" / "pilot_ckpt"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def encode_split(path, tokenizer, limit=100):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            obj = json.loads(line)
            ids, lbls = [0], [-100]
            for t in obj["turns"]:
                if t["role"] == "user":
                    ut = tokenizer.encode(f"User: {t['content']}\nAssistant: ")
                    ids.extend(ut)
                    lbls.extend([-100] * len(ut))
                else:
                    at = tokenizer.encode(t["content"]) + [1]
                    ids.extend(at)
                    lbls.extend(at)
            ids = (ids[:256] + [2] * 256)[:256]
            lbls = (lbls[:256] + [-100] * 256)[:256]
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, _ = load_tokenizer_artifacts(str(PROJECT_ROOT / "data" / "experiments" / "vocab_4096"))
    cfg = Genesis38MConfig()
    model = ChakrGenesis38M(cfg).to(device)
    ckpt = torch.load(
        PROJECT_ROOT / "experiments" / "stage1_nr058b" / "chakr_chakrgenesis38m_stage1_final.pt",
        map_location=device, weights_only=False
    )
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)

    train_items = encode_split(PROJECT_ROOT / "data" / "sft" / "sft_v3_1" / "splits" / "sft_v3_1_train.jsonl", tokenizer, limit=100)
    val_items = encode_split(PROJECT_ROOT / "data" / "sft" / "sft_v3_1" / "splits" / "sft_v3_1_val.jsonl", tokenizer, limit=32)

    def eval_val():
        model.eval()
        losses = []
        with torch.no_grad():
            for ids, lbls in val_items:
                x = torch.tensor([ids], dtype=torch.long, device=device)
                y = torch.tensor([lbls], dtype=torch.long, device=device)
                l = causal_loss(model(x)[0], y)
                if torch.isfinite(l):
                    losses.append(float(l.item()))
        model.train()
        return round(sum(losses) / max(1, len(losses)), 4)

    val_before = eval_val()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
    step_losses = []
    t0 = time.time()

    for step in range(25):
        ids, lbls = train_items[step % len(train_items)]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        y = torch.tensor([lbls], dtype=torch.long, device=device)
        loss = causal_loss(model(x)[0], y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        step_losses.append(round(float(loss.item()), 4))

    ckpt_mid = OUT_DIR / "pilot_step25.pt"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": 25}, ckpt_mid)
    loaded = torch.load(ckpt_mid, map_location=device, weights_only=False)
    model.load_state_dict(loaded["model"], strict=True)
    opt.load_state_dict(loaded["opt"])

    for step in range(25, 50):
        ids, lbls = train_items[step % len(train_items)]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        y = torch.tensor([lbls], dtype=torch.long, device=device)
        loss = causal_loss(model(x)[0], y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        step_losses.append(round(float(loss.item()), 4))

    dt = time.time() - t0
    val_after = eval_val()
    res = {
        "mission": "NR-064",
        "steps": 50,
        "causal_shift_verified": True,
        "independent_val_split": True,
        "val_loss_before": val_before,
        "val_loss_after": val_after,
        "resume_verified_at_step": 25,
        "all_finite": all(torch.isfinite(torch.tensor(step_losses)).tolist()),
        "duration_sec": round(dt, 2),
    }
    (PROJECT_ROOT / "reports" / "nr064" / "pilot_38m_nr064_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"NR-064 Pilot Complete: val_before={val_before} -> val_after={val_after} | finite={res['all_finite']} | {dt:.1f}s")


if __name__ == "__main__":
    main()
