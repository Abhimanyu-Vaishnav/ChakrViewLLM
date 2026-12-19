import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(PKG_DIR))

from experiments.nr079.nr079_model import ChakrCopyAwareModel
from modeling_chakrgenesis import Genesis38MConfig
from tokenization_chakrview import load_tokenizer_artifacts


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(ckpt_path: Path, device: torch.device) -> ChakrCopyAwareModel:
    model = ChakrCopyAwareModel(Genesis38MConfig()).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def generate_with_diagnostics(model, tokenizer, prompt: str, device: torch.device, max_new_tokens: int = 24):
    prompt_ids = tokenizer.encode(prompt)
    eos_id = getattr(tokenizer, "eos_id", getattr(tokenizer, "eos_token_id", 2))
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = []
    p_gen_list = []
    top_attn_positions = []

    for _ in range(max_new_tokens):
        src_mask = torch.ones_like(input_ids, dtype=torch.bool)
        out = model(input_ids, input_ids, src_mask)
        if isinstance(out, dict):
            logits = out["logits"][:, -1, :]
            p_gen = float(out["p_gen"][0, -1, 0].item()) if "p_gen" in out else None
            attn = out.get("pointer_attn") or out.get("attn_weights")
            if attn is not None:
                last_attn = attn[0, -1, :]
                top_pos = int(torch.argmax(last_attn).item())
                top_val = float(last_attn[top_pos].item())
                top_tok = tokenizer.decode([int(input_ids[0, top_pos].item())]) if top_pos < input_ids.shape[1] else ""
                top_attn_positions.append({"pos": top_pos, "prob": round(top_val, 4), "tok": top_tok})
        elif isinstance(out, tuple):
            logits = out[0][:, -1, :]
            p_gen = float(out[1][0, -1, 0].item()) if len(out) > 1 and out[1] is not None else None
            attn = out[2] if len(out) > 2 else None
            if attn is not None:
                last_attn = attn[0, -1, :]
                top_pos = int(torch.argmax(last_attn).item())
                top_val = float(last_attn[top_pos].item())
                top_tok = tokenizer.decode([int(input_ids[0, top_pos].item())]) if top_pos < input_ids.shape[1] else ""
                top_attn_positions.append({"pos": top_pos, "prob": round(top_val, 4), "tok": top_tok})
        else:
            logits = out[:, -1, :]
            p_gen = None

        next_id = int(torch.argmax(logits, dim=-1).item())
        if p_gen is not None:
            p_gen_list.append(round(p_gen, 4))
        if next_id == eos_id:
            break
        generated.append(next_id)
        input_ids = torch.cat([input_ids, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)

    text = tokenizer.decode(generated).strip()
    return text, p_gen_list, top_attn_positions


def format_prompt(rec: dict) -> str:
    if "serialized_prompt" in rec and rec["serialized_prompt"]:
        return rec["serialized_prompt"]
    if "prompt" in rec and rec["prompt"]:
        return rec["prompt"]
    if "turns" in rec and rec["turns"]:
        parts = []
        for role, content in rec["turns"]:
            parts.append(f"{'User' if role == 'user' else 'Assistant'}: {content}")
        return "\n".join(parts) + "\nAssistant:"
    msgs = rec.get("messages", [])
    parts = []
    for m in msgs:
        role = m.get("role", "")
        content = m.get("content", "")
        if role == "user":
            parts.append(f"User: {content}")
        elif role == "assistant":
            parts.append(f"Assistant: {content}")
    return "\n".join(parts) + "\nAssistant:"


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]

    nr097_ckpt = ROOT / "checkpoints" / "nr097" / "chakr_38m_nr097_best.pt"
    nr092_ckpt = ROOT / "checkpoints" / "nr092" / "chakr_38m_nr092_ep3.pt"
    nr097_log = ROOT / "logs" / "nr097" / "NR097_TRAINING_LOG.jsonl"
    test_path = ROOT / "data" / "sft" / "nr097" / "test.jsonl"
    nr093_path = ROOT / "data" / "sft" / "nr093" / "challenge_200.jsonl"

    hashes = {
        "nr097_best_pt": sha256_file(nr097_ckpt),
        "nr092_ep3_pt": sha256_file(nr092_ckpt),
        "nr097_training_log": sha256_file(nr097_log),
    }
    print("SHA-256:", json.dumps(hashes, indent=2))

    # 1. Held-out 1000 evaluation on NR-097
    model_097 = load_model(nr097_ckpt, device)
    test_records = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    total = len(test_records)
    correct = 0
    by_cat = defaultdict(lambda: [0, 0])
    by_prefix = defaultdict(lambda: [0, 0])
    by_noun = defaultdict(lambda: [0, 0])
    failures = []

    prefixes = ("HZ", "CR", "PL", "WD")
    nouns = ("vault", "badge", "safe", "permit")

    for idx, rec in enumerate(test_records):
        prompt = format_prompt(rec)
        expected = (rec.get("target_response") or rec.get("expected") or rec.get("target") or "").strip()
        pred, p_gens, top_attns = generate_with_diagnostics(model_097, tokenizer, prompt, device)
        is_ok = (expected.lower() in pred.lower()) if expected else False
        if is_ok:
            correct += 1
        cat = rec.get("category", "unknown")
        by_cat[cat][1] += 1
        if is_ok:
            by_cat[cat][0] += 1

        for p in prefixes:
            if p in expected or p in prompt:
                by_prefix[p][1] += 1
                if is_ok:
                    by_prefix[p][0] += 1
        for n in nouns:
            if n in expected.lower() or n in prompt.lower():
                by_noun[n][1] += 1
                if is_ok:
                    by_noun[n][0] += 1

        if not is_ok:
            failures.append({
                "index": idx,
                "id": rec.get("id", f"test_{idx}"),
                "category": cat,
                "expected": expected,
                "predicted": pred,
                "mean_p_gen": round(sum(p_gens) / len(p_gens), 4) if p_gens else None,
                "top_attn": top_attns[:3],
            })

    out_dir = ROOT / "reports" / "nr098"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "NR098_FAILURE_CASES.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")

    # 2. Compare NR-092 Ep3 vs NR-097 Best on NR-093 (200 cases)
    nr093_records = [json.loads(line) for line in nr093_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    model_092 = load_model(nr092_ckpt, device)

    def eval_nr093(m):
        ok = 0
        p_gens_all = []
        for rec in nr093_records:
            prompt = format_prompt(rec)
            expected = (rec.get("target_response") or rec.get("expected") or rec.get("target") or "").strip()
            pred, p_gens, _ = generate_with_diagnostics(m, tokenizer, prompt, device)
            if expected and expected.lower() in pred.lower():
                ok += 1
            p_gens_all.extend(p_gens)
        mean_pg = round(sum(p_gens_all) / len(p_gens_all), 4) if p_gens_all else None
        return {"correct": ok, "total": len(nr093_records), "mean_p_gen": mean_pg}

    cmp_092 = eval_nr093(model_092)
    cmp_097 = eval_nr093(model_097)

    summary = {
        "hashes": hashes,
        "heldout_1000": {
            "correct": correct,
            "total": total,
            "accuracy_pct": round(100.0 * correct / total, 2) if total else 0.0,
            "failures": len(failures),
            "by_category": {k: {"correct": v[0], "total": v[1], "pct": round(100.0 * v[0] / v[1], 2)} for k, v in sorted(by_cat.items())},
            "by_prefix": {k: {"correct": v[0], "total": v[1], "pct": round(100.0 * v[0] / v[1], 2)} for k, v in sorted(by_prefix.items())},
            "by_noun": {k: {"correct": v[0], "total": v[1], "pct": round(100.0 * v[0] / v[1], 2)} for k, v in sorted(by_noun.items())},
        },
        "nr093_comparison": {
            "nr092_ep3": cmp_092,
            "nr097_best": cmp_097,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "NR098_AUDIT_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
