"""NR-089 Phase E.2: Remove 9 train-validation greeting overlaps and update manifest."""
import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "sft" / "nr089"
OUT_REP = PROJECT_ROOT / "reports" / "nr089"

tr = [json.loads(l) for l in (DATA_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
va = [json.loads(l) for l in (DATA_DIR / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
tr_prompts = {r["serialized_prompt"] for r in tr}
va_clean = [r for r in va if r["serialized_prompt"] not in tr_prompts]
(DATA_DIR / "validation.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in va_clean) + "\n", encoding="utf-8")

manifest = json.loads((OUT_REP / "NR089_DATASET_MANIFEST.json").read_text(encoding="utf-8"))
manifest["val_total"] = len(va_clean)
manifest["val_sha256"] = hashlib.sha256((DATA_DIR / "validation.jsonl").read_bytes()).hexdigest()
(OUT_REP / "NR089_DATASET_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"VAL_CLEANED: {len(va)} -> {len(va_clean)} (removed {len(va) - len(va_clean)} overlaps)")
