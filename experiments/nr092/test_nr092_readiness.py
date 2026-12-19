"""NR-092 Engine Compatibility & Metadata-Integrity Checkpoint-Selection Tests."""
import hashlib
import math
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nr092_config import NR092_CONFIG
from select_nr092_checkpoint import (
    EXPECTED_SUITE_VERSION,
    select_best_eligible_checkpoint,
    select_best_eligible_checkpoint_with_reasons,
)


def main():
    assert NR092_CONFIG["run_name"] == "nr092"
    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "ep1.pt"
        p2 = Path(td) / "ep2.pt"
        p1.write_bytes(b"ckpt_ep1_bytes")
        p2.write_bytes(b"ckpt_ep2_bytes")
        s1 = hashlib.sha256(p1.read_bytes()).hexdigest()
        s2 = hashlib.sha256(p2.read_bytes()).hexdigest()

        base = {
            "checkpoint_path": str(p1), "ckpt_sha256": s1,
            "suite_version": EXPECTED_SUITE_VERSION, "factstore_enabled": False,
            "locked_200": 160, "nr083_100": 52, "nr086_phrasing": 20, "val_loss": 0.12,
        }

        # Negative cases
        bad_hash = {**base, "ckpt_sha256": "0" * 64}
        missing_file = {**base, "checkpoint_path": str(Path(td) / "nope.pt")}
        missing_meta = {k: v for k, v in base.items() if k != "suite_version"}
        bad_suite = {**base, "suite_version": "wrong_v0"}
        fs_enabled = {**base, "factstore_enabled": True}
        nan_metric = {**base, "val_loss": float("nan")}
        below_thresh = {**base, "locked_200": 140}

        best_none, rejs = select_best_eligible_checkpoint_with_reasons(
            [bad_hash, missing_file, missing_meta, bad_suite, fs_enabled, nan_metric, below_thresh]
        )
        assert best_none is None and len(rejs) == 7

        # Eligible selection among multiple
        elig2 = {**base, "checkpoint_path": str(p2), "ckpt_sha256": s2, "val_loss": 0.10}
        best = select_best_eligible_checkpoint([bad_hash, base, elig2])
        assert best is not None and best["ckpt_sha256"] == s2
        assert p1.read_bytes() == b"ckpt_ep1_bytes" and p2.read_bytes() == b"ckpt_ep2_bytes"
    print("NR092_METADATA_INTEGRITY_TESTS: PASS")


if __name__ == "__main__":
    main()
