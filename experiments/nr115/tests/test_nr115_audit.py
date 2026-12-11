"""Unit tests for NR-115 supervision audit."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "experiments" / "nr115"


class TestNR115Audit(unittest.TestCase):
    def test_abstention_has_zero_negative_relevance_tokens(self):
        diag = json.loads((OUT_DIR / "supervision_diagnostics.json").read_text(encoding="utf-8"))
        self.assertGreater(diag["abstention"]["records"], 0)
        self.assertEqual(diag["abstention"]["rel_neg_tokens"], 0)
        self.assertEqual(diag["abstention"]["rel_pos_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
