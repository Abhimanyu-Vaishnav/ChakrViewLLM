"""Unit tests for NR-114 audit artifacts."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "experiments" / "nr114"


class TestNR114Audit(unittest.TestCase):
    def test_artifacts_exist_and_valid(self):
        parity = json.loads((OUT_DIR / "tensor_parity_report.json").read_text(encoding="utf-8"))
        self.assertEqual(parity["max_abs_diff_p_mix"], 0.0)
        self.assertFalse(parity["all_masked_has_nan"])

        abst = json.loads((OUT_DIR / "abstention_case_comparison.json").read_text(encoding="utf-8"))
        self.assertEqual(abst["nr111_wrong_id_copies"], 40)


if __name__ == "__main__":
    unittest.main()
