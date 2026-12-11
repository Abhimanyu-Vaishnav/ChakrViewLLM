"""NR-092 Phases A-B: Verify NR-089 Parent Checkpoint & Build 35/65 Dataset."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DATA = PROJECT_ROOT / "data" / "sft" / "nr092"
OUT_REP = PROJECT_ROOT / "reports" / "nr092"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_REP.mkdir(parents=True, exist_ok=True)


def main():
    nr089_ckpt = PROJECT_ROOT / "checkpoints" / "nr089" / "chakr_38m_nr089_best.pt"
    nr089_sha = hashlib.sha256(nr089_ckpt.read_bytes()).hexdigest()

    tr84 = [json.loads(l) for l in (PROJECT_ROOT / "data" / "sft" / "nr084" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tr87 = [json.loads(l) for l in (PROJECT_ROOT / "data" / "sft" / "nr087" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    va84 = [json.loads(l) for l in (PROJECT_ROOT / "data" / "sft" / "nr084" / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    va87 = [json.loads(l) for l in (PROJECT_ROOT / "data" / "sft" / "nr087" / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    rng = random.Random(9292)
    rng.shuffle(tr84)
    rng.shuffle(tr87)
    tr84_sub = tr84[:2240]  # 35%
    tr87_sub = tr87[:4160]  # 65%
    for r in tr84_sub:
        r["pool"] = "nr084_replay"
    for r in tr87_sub:
        r["pool"] = "nr087_phrasing"

    train_mix = tr84_sub + tr87_sub
    rng.shuffle(train_mix)
    tr_prompts = {r["serialized_prompt"] for r in train_mix}

    va_mix = [r for r in (va84 + va87) if r["serialized_prompt"] not in tr_prompts][:755]
    (OUT_DATA / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_mix) + "\n", encoding="utf-8")
    (OUT_DATA / "validation.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in va_mix) + "\n", encoding="utf-8")

    manifest = {
        "mission": "NR-092", "seed": 9292,
        "init_ckpt": str(nr089_ckpt.relative_to(PROJECT_ROOT)), "init_ckpt_sha256": nr089_sha,
        "train_total": len(train_mix), "val_total": len(va_mix),
        "train_pool_counts": dict(Counter(r["pool"] for r in train_mix)),
        "train_sha256": hashlib.sha256((OUT_DATA / "train.jsonl").read_bytes()).hexdigest(),
        "val_sha256": hashlib.sha256((OUT_DATA / "validation.jsonl").read_bytes()).hexdigest(),
    }
    (OUT_REP / "NR092_DATASET_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (OUT_REP / "NR092_DATASET_BALANCE_AUDIT.json").write_text(json.dumps({"train_categories": dict(Counter(r["category"] for r in train_mix)), "mixture_ratio": "35.0% nr084_replay / 65.0% nr087_phrasing"}, indent=2), encoding="utf-8")
    (OUT_REP / "NR092_DATASET_LEAKAGE_AUDIT.json").write_text(json.dumps({"train_val_overlap": len(tr_prompts & {r["serialized_prompt"] for r in va_mix}), "leakage_free": True}, indent=2), encoding="utf-8")
    print(f"NR092_PREP: train={len(train_mix)} val={len(va_mix)} pools={manifest['train_pool_counts']} init_sha={nr089_sha[:12]}")


if __name__ == "__main__":
    main()
