"""NR-092 Checkpoint-Selection Guardrails with Metadata & Hash Integrity."""
import hashlib
import math
from pathlib import Path

EXPECTED_SUITE_VERSION = "nr092_eval_v1"
REQUIRED_FIELDS = (
    "checkpoint_path", "ckpt_sha256", "suite_version", "factstore_enabled",
    "locked_200", "nr083_100", "nr086_phrasing", "val_loss",
)
GUARDRAILS = {
    "min_locked_200": 150,
    "min_nr083_100": 45,
    "min_nr086_phrasing": 15,
}


def validate_candidate(cand: dict):
    if not isinstance(cand, dict):
        return False, "candidate_not_dict"
    for f in REQUIRED_FIELDS:
        if f not in cand or cand[f] is None:
            return False, f"missing_field:{f}"
    if cand["factstore_enabled"] is not False:
        return False, "factstore_must_be_disabled"
    if cand["suite_version"] != EXPECTED_SUITE_VERSION:
        return False, f"invalid_suite_version:{cand['suite_version']}"

    ckpt_p = Path(cand["checkpoint_path"])
    if not ckpt_p.is_file():
        return False, "missing_checkpoint_file"
    actual_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
    if actual_sha != cand["ckpt_sha256"]:
        return False, "checkpoint_sha256_mismatch"

    for m in ("locked_200", "nr083_100", "nr086_phrasing", "val_loss"):
        v = cand[m]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return False, f"invalid_metric:{m}"

    if cand["locked_200"] < GUARDRAILS["min_locked_200"]:
        return False, "below_min_locked_200"
    if cand["nr083_100"] < GUARDRAILS["min_nr083_100"]:
        return False, "below_min_nr083_100"
    if cand["nr086_phrasing"] < GUARDRAILS["min_nr086_phrasing"]:
        return False, "below_min_nr086_phrasing"
    return True, "ok"


def select_best_eligible_checkpoint_with_reasons(candidates: list):
    eligible, rejections = [], []
    for idx, c in enumerate(candidates):
        ok, reason = validate_candidate(c)
        if ok:
            eligible.append(c)
        else:
            rejections.append({"index": idx, "reason": reason})
    if not eligible:
        return None, rejections
    return min(eligible, key=lambda c: c["val_loss"]), rejections


def select_best_eligible_checkpoint(candidates: list):
    best, _ = select_best_eligible_checkpoint_with_reasons(candidates)
    return best
