"""NR-100 Input, Hash, and FactStore Integrity Validation."""
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_factstore_disabled(contract: Dict[str, Any]) -> None:
    if contract.get("factstore_enabled", True) is not False:
        raise RuntimeError("Integrity violation: factstore_enabled must be false")
    if contract.get("deterministic_retrieval_enabled", True) is not False:
        raise RuntimeError("Integrity violation: deterministic_retrieval_enabled must be false")


def verify_checkpoint(path: Path, expected_sha256: str) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"Checkpoint SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual}")
    return actual


def load_and_validate_jsonl(path: Path, required_fields: List[str]) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")
    records = []
    invalid_records = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            invalid_records.append({"line": idx + 1, "reason": f"json_decode_error: {exc}"})
            continue
        missing = [f for f in required_fields if f not in rec]
        if missing:
            invalid_records.append({"line": idx + 1, "id": rec.get("id"), "reason": f"missing_fields: {missing}"})
            continue
        records.append(rec)
    return {
        "sha256": sha256_file(path),
        "records": records,
        "invalid_records": invalid_records,
    }
