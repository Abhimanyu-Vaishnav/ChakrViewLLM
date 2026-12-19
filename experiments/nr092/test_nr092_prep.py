"""NR-092 Pre-Training Tests (No real model training)."""
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nr092_config import NR092_CONFIG

manifest = json.loads((PROJECT_ROOT / "reports" / "nr092" / "NR092_DATASET_MANIFEST.json").read_text(encoding="utf-8"))
leak = json.loads((PROJECT_ROOT / "reports" / "nr092" / "NR092_DATASET_LEAKAGE_AUDIT.json").read_text(encoding="utf-8"))
assert manifest["train_total"] == 6400
assert manifest["train_pool_counts"] == {"nr087_phrasing": 4160, "nr084_replay": 2240}
assert leak["train_val_overlap"] == 0
assert NR092_CONFIG["lr"] == 2e-5 and NR092_CONFIG["max_epochs"] == 3
assert hashlib.sha256((PROJECT_ROOT / "release/chakrview-conversational-alpha-v0.2.0/chakr_38m_nr072_v020.pt").read_bytes()).hexdigest() == "805db0c176fb199413e0147c93302026580e7fe4cbe59230add6779f486f6c5b"
print("NR092_PREP_TESTS: PASS")
