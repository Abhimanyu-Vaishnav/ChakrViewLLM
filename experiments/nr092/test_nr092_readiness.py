"""NR-092 Engine Compatibility & Checkpoint-Selection Guardrail Tests."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nr092_config import NR092_CONFIG
from select_nr092_checkpoint import select_best_eligible_checkpoint


def main():
    assert NR092_CONFIG["run_name"] == "nr092"
    assert NR092_CONFIG["lr"] == 2e-5
    assert NR092_CONFIG["max_epochs"] == 3

    cands = [
        {"epoch": 1, "val_loss": 0.10, "locked_200": 130, "nr083_100": 50, "nr086_phrasing": 20},  # ineligible (locked_200 < 150)
        {"epoch": 2, "val_loss": 0.12, "locked_200": 165, "nr083_100": 54, "nr086_phrasing": 25},  # eligible
        {"epoch": 3, "val_loss": 0.11, "locked_200": 160, "nr083_100": 52, "nr086_phrasing": 28},  # eligible, lower val_loss
    ]
    best = select_best_eligible_checkpoint(cands)
    assert best is not None and best["epoch"] == 3

    none_elig = select_best_eligible_checkpoint([cands[0]])
    assert none_elig is None
    print("NR092_READINESS_TESTS: PASS")


if __name__ == "__main__":
    main()
