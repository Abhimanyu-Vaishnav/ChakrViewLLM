"""NR-102 Canonical Evaluation Wrapper (Delegates to NR-100 Canonical Evaluator)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "nr100"))

from evaluate_canonical import main as run_canonical_eval

if __name__ == "__main__":
    run_canonical_eval()
