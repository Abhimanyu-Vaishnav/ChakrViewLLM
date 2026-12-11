"""NR-089 Phases A-C: Verify Hashes & Construct 50/50 Replay + Paraphrase Dataset."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DATA = PROJECT_ROOT / "data" / "sft" / "nr089"
OUT_REP = PROJECT_ROOT / "reports" / "nr089"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_REP.mkdir(parents=True, exist_ok=True)


def main():
    nr084_ckpt = PROJECT_ROOT / "experiments" / "nr084" / "checkpoints" / "chakr_38m_nr084_best.pt"
    nr084_sha = hashlib.sha256(nr084_ckpt.read_bytes()).hexdigest()

    tr84 = [json.loads(l) for l in (PROJECT_ROOT / "data" / "sft" / "nr084" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tr87 = [json.loads(l) for l in (PROJECT_ROOT / "data" / "sft" / "nr087" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    va84 = [json.loads(l) for l in (PROJECT_ROOT / "data" / "sft" / "nr084" / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    va87 = [json.loads(l) for l in (PROJECT_ROOT / "data" / "sft" / "nr087" / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    rng = random.Random(8989)
    rng.shuffle(tr87)
    tr87_sub = tr87[:len(tr84)]  # 3,200 + 3,200 = 6,400 (exact 50/50)
    rng.shuffle(va87)
    va87_sub = va87[:len(va84)]  # 400 + 400 = 800 (exact 50/50)

    for r in tr84 + va84:
        r["pool"] = "nr084_replay"
    for r in tr87_sub + va87_sub:
        r["pool"] = "nr087_phrasing"

    train_mix = tr84 + tr87_sub
    val_mix = va84 + va87_sub
    rng.shuffle(train_mix)
    rng.shuffle(val_mix)

    (OUT_DATA / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_mix) + "\n", encoding="utf-8")
    (OUT_DATA / "validation.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_mix) + "\n", encoding="utf-8")

    manifest = {
        "mission": "NR-089",
        "seed": 8989,
        "init_ckpt": str(nr084_ckpt.relative_to(PROJECT_ROOT)),
        "init_ckpt_sha256": nr084_sha,
        "train_total": len(train_mix),
        "val_total": len(val_mix),
        "train_pool_counts": dict(Counter(r["pool"] for r in train_mix)),
        "val_pool_counts": dict(Counter(r["pool"] for r in val_mix)),
        "train_sha256": hashlib.sha256((OUT_DATA / "train.jsonl").read_bytes()).hexdigest(),
        "val_sha256": hashlib.sha256((OUT_DATA / "validation.jsonl").read_bytes()).hexdigest(),
    }
    (OUT_REP / "NR089_DATASET_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (OUT_REP / "NR089_DATASET_BALANCE_AUDIT.json").write_text(json.dumps({
        "train_categories": dict(Counter(r["category"] for r in train_mix)),
        "val_categories": dict(Counter(r["category"] for r in val_mix)),
        "mixture_ratio": "50.0% nr084_replay / 50.0% nr087_phrasing",
    }, indent=2), encoding="utf-8")
    print(f"NR089_PREP: train={len(train_mix)} val={len(val_mix)} init_sha={nr084_sha[:12]}")


if __name__ == "__main__":
    main()
