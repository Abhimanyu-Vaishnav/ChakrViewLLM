"""Unit tests for NR-141..145 release readiness audit."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


class TestNR141_145(unittest.TestCase):
    def test_release_decision_and_hashes(self):
        dec = json.loads((ROOT / "experiments" / "nr141_145" / "final_release_decision.json").read_text(encoding="utf-8"))
        self.assertEqual(dec["classification"], "EXPERIMENTAL_RESEARCH_RELEASE_READY")
        self.assertEqual(dec["hashes"]["nr097_best"], "ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f")


if __name__ == "__main__":
    unittest.main()
