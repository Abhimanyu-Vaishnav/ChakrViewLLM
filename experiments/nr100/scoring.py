"""NR-100 Canonical Scoring Module (Separate Exact-Match, Keyword, and Structural Metrics)."""
from typing import Any, Dict, Optional, Tuple


DEFAULT_ABSTENTION_KEYWORDS = (
    "don't know",
    "not sure",
    "not provided",
    "missing",
    "wasn't",
    "no secondary",
    "no backup",
)


def normalize_text(text: Optional[str]) -> str:
    if text is None:
        return ""
    return " ".join(text.strip().lower().split())


def score_case(
    category: str,
    expected: Any,
    raw_response: Optional[str],
    abstention_keywords: Tuple[str, ...] = DEFAULT_ABSTENTION_KEYWORDS,
    natural_conv_min_chars: int = 2,
) -> Dict[str, Any]:
    """Score a single case with explicit PASS / FAIL / INVALID status and separate metric_type."""
    if raw_response is None:
        return {
            "status": "INVALID",
            "metric_type": "invalid",
            "normalized_response": "",
            "failure_type": "generation_error",
        }

    norm = normalize_text(raw_response)

    if category == "natural_conv" or expected is None:
        ok = len(raw_response.strip()) >= natural_conv_min_chars
        return {
            "status": "PASS" if ok else "FAIL",
            "metric_type": "structural_natural_conv",
            "normalized_response": norm,
            "failure_type": None if ok else "empty_or_short_response",
        }

    if category == "abstention" or str(expected).strip().upper() == "ABSTAIN":
        ok = any(k in norm for k in abstention_keywords)
        return {
            "status": "PASS" if ok else "FAIL",
            "metric_type": "abstention_keyword",
            "normalized_response": norm,
            "failure_type": None if ok else "missed_abstention",
        }

    exp_str = str(expected).strip()
    if not exp_str:
        return {
            "status": "INVALID",
            "metric_type": "invalid",
            "normalized_response": norm,
            "failure_type": "empty_expected",
        }

    ok = exp_str.lower() in norm
    return {
        "status": "PASS" if ok else "FAIL",
        "metric_type": "exact_match",
        "normalized_response": norm,
        "failure_type": None if ok else "exact_match_miss",
    }
