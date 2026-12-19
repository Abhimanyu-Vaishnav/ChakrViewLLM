"""Unit tests for NR-119 forensic artifacts."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "experiments" / "nr119"


class TestNR119Forensics(unittest.TestCase):
    def test_frozen_params_unchanged_and_artifacts_valid(self):
        pdiff = json.loads((OUT_DIR / "parameter_diff.json").read_text(encoding="utf-8"))
        self.assertEqual(pdiff["frozen_max_abs_diff"], 0.0)
        parity = json.loads((OUT_DIR / "inference_parity_report.json").read_text(encoding="utf-8"))
        self.assertTrue(parity["strict_load"])
        self.assertFalse(parity["factstore_enabled"])


if __name__ == "__main__":
    unittest.main()
