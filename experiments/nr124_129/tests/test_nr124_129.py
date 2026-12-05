"""Unit tests for NR-124..129 master investigation."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


class TestNR124_129(unittest.TestCase):
    def test_master_summary_and_frozen_diff(self):
        m = json.loads((ROOT / "experiments" / "nr124_129" / "master_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(m["verdict"], "ROOT_CAUSE_IDENTIFIED")
        self.assertEqual(m["frozen_max_abs_diff"], 0.0)


if __name__ == "__main__":
    unittest.main()
