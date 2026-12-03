"""NR-092 Checkpoint-Selection Guardrails (Post-Training Candidate Comparison)."""

GUARDRAILS = {
    "min_locked_200": 150,    # Prevent severe regression below NR-089 (168/200)
    "min_nr083_100": 45,      # Prevent catastrophic forgetting below NR-089 (52/100)
    "min_nr086_phrasing": 15, # Require phrasing gain over NR-089 (8/100)
}


def is_eligible(cand: dict) -> bool:
    return (
        cand.get("locked_200", 0) >= GUARDRAILS["min_locked_200"]
        and cand.get("nr083_100", 0) >= GUARDRAILS["min_nr083_100"]
        and cand.get("nr086_phrasing", 0) >= GUARDRAILS["min_nr086_phrasing"]
    )


def select_best_eligible_checkpoint(candidates: list):
    eligible = [c for c in candidates if is_eligible(c)]
    if not eligible:
        return None
    return min(eligible, key=lambda c: c["val_loss"])
