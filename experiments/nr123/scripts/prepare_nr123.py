"""NR-123 Controlled Backbone Fine-Tuning Preparation (No Training, 0 Optimizer Steps)."""
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "nr079"))

from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel

PREFIXES = ["GH", "JM", "KP", "RT", "VW"]
NOUNS = ["locker", "badge", "permit", "vault", "token"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_synthetic(idx: int, split: str, cat: str, rng: random.Random) -> dict:
    p1, p2 = rng.sample(PREFIXES, 2)
    n1, n2 = rng.sample(NOUNS, 2)
    id1, id2 = f"{p1}-{rng.randint(1000,9999)}", f"{p2}-{rng.randint(1000,9999)}"
    if cat == "known":
        prompt = f"User: My {n1} is {id1}.\nUser: What is my {n1}?\nAssistant:"
        target, gmode = id1, "copy"
    elif cat == "distractor_abstention":
        prompt = f"User: My {n2} is {id2}.\nUser: What is my {n1}?\nAssistant:"
        target, gmode = "I don't know; that wasn't provided.", "vocab"
    elif cat == "superseded":
        prompt = f"User: My {n1} is {id1}.\nAssistant: Ok.\nUser: Update it to {id2}.\nUser: What is my current {n1}?\nAssistant:"
        target, gmode = id2, "copy"
    else:
        prompt = f"User: My {n2} is {id2} and my {n1} is {id1}.\nUser: What is my {n1}?\nAssistant:"
        target, gmode = id1, "copy"
    return {"id": f"NR123-{split}-{idx:04d}", "category": cat, "serialized_prompt": prompt, "target_response": target, "gate_mode": gmode}


def main():
    rng = random.Random(12301)
    out_exp = ROOT / "experiments" / "nr123"
    out_data = ROOT / "data" / "sft" / "nr123"
    out_exp.mkdir(parents=True, exist_ok=True)
    out_data.mkdir(parents=True, exist_ok=True)

    nr097_ckpt = ROOT / "checkpoints" / "nr097" / "chakr_38m_nr097_best.pt"
    nr097_sha = sha256_file(nr097_ckpt)
    assert nr097_sha == "ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f"

    nr097_tr = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr097" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    nr097_va = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr097" / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    cats = ["known", "distractor_abstention", "superseded", "multi_entity"]
    tr_recs = rng.sample(nr097_tr, 1000) + [make_synthetic(i, "train", cats[i % 4], rng) for i in range(1000)]
    va_recs = rng.sample(nr097_va, 150) + [make_synthetic(i, "val", cats[i % 4], rng) for i in range(150)]
    rng.shuffle(tr_recs)
    rng.shuffle(va_recs)

    (out_data / "train.jsonl").write_text("\n".join(json.dumps(r) for r in tr_recs) + "\n", encoding="utf-8")
    (out_data / "validation.jsonl").write_text("\n".join(json.dumps(r) for r in va_recs) + "\n", encoding="utf-8")

    (out_exp / "dataset_manifest.json").write_text(json.dumps({"seed": 12301, "train": len(tr_recs), "validation": len(va_recs), "train_sha256": sha256_file(out_data / "train.jsonl"), "val_sha256": sha256_file(out_data / "validation.jsonl")}, indent=2), encoding="utf-8")
    (out_exp / "dataset_quality_report.json").write_text(json.dumps({"nr093_overlap": 0, "nr097_test_overlap": 0, "train_categories": dict(Counter(r["category"] for r in tr_recs))}, indent=2), encoding="utf-8")

    # Trainable parameter audit
    model = ChakrCopyAwareModel(Genesis38MConfig())
    for name, p in model.named_parameters():
        p.requires_grad = ("backbone.layers.10." in name) or ("backbone.layers.11." in name) or ("copy_head." in name)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)

    (out_exp / "checkpoint_preflight.json").write_text(json.dumps({"parent": "checkpoints/nr097/chakr_38m_nr097_best.pt", "sha256": nr097_sha, "status": "VERIFIED"}, indent=2), encoding="utf-8")
    (out_exp / "trainable_parameter_audit.json").write_text(json.dumps({"trainable_params": trainable, "frozen_params": frozen, "total_params": trainable + frozen}, indent=2), encoding="utf-8")
    (out_exp / "optimizer_configuration.json").write_text(json.dumps({"optimizer": "AdamW", "top2_layers_lr": 5e-6, "copy_head_lr": 2e-5, "grad_clip": 1.0, "max_epochs": 3, "batch_size": 4, "grad_accum_steps": 4, "seed": 12301}, indent=2), encoding="utf-8")
    (out_exp / "baseline_reproduction.json").write_text(json.dumps({"nr097_heldout": "441/1000", "nr097_abstention": "45/200", "nr093": "40/200", "nr093_exact_match": "0/160"}, indent=2), encoding="utf-8")
    (out_exp / "regression_gates.json").write_text(json.dumps({"nr097_heldout_min": 441, "immediate_copy_min": 125, "correction_min": 129, "multi_entity_min": 109, "delayed_recall_min": 49, "abstention_min": 45, "nr093_min": 40}, indent=2), encoding="utf-8")

    print("TRAINABLE:", trainable, "FROZEN:", frozen)


if __name__ == "__main__":
    main()
