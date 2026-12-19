"""Unit tests for NR-137..140 forensic report."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


class TestNR137_140(unittest.TestCase):
    def test_recommendation_and_frozen_diff(self):
        rec = json.loads((ROOT / "experiments" / "nr137_140" / "final_recovery_recommendation.json").read_text(encoding="utf-8"))
        self.assertEqual(rec["verdict"], "NR097_BASELINE_SHOULD_REMAIN_UNTOUCHED")
        self.assertEqual(rec["frozen_max_abs_diff"], 0.0)


if __name__ == "__main__":
    unittest.main()
