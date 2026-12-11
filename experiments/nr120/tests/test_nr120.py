"""Unit tests for NR-120 calibration artifacts."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "experiments" / "nr120"


class TestNR120Calibration(unittest.TestCase):
    def test_artifacts_and_verdict(self):
        sel = json.loads((OUT_DIR / "selected_calibration_config.json").read_text(encoding="utf-8"))
        self.assertEqual(sel["status"], "NO_SAFE_CALIBRATION_FOUND")
        base = json.loads((OUT_DIR / "baseline_gate_statistics.json").read_text(encoding="utf-8"))
        self.assertEqual(base["abstention"], "14/64")


if __name__ == "__main__":
    unittest.main()
