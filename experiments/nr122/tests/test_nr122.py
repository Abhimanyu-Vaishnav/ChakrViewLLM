"""Unit tests for NR-122 statistical validation."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "experiments" / "nr122"


class TestNR122Validation(unittest.TestCase):
    def test_dataset_and_probe_results(self):
        dm = json.loads((OUT_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(dm["total"], 500)
        self.assertEqual(dm["analysis"], 300)
        self.assertEqual(dm["validation"], 200)
        pr = json.loads((OUT_DIR / "linear_probe_results.json").read_text(encoding="utf-8"))
        self.assertIn("known_vs_distractor_val_acc", pr)


if __name__ == "__main__":
    unittest.main()
