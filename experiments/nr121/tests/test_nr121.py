"""Unit tests for NR-121 backbone representation probe."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "experiments" / "nr121"


class TestNR121Probe(unittest.TestCase):
    def test_artifacts_and_verdict(self):
        fa = json.loads((OUT_DIR / "failure_attribution.json").read_text(encoding="utf-8"))
        self.assertEqual(fa["verdict"], "GATE_INPUT_SIGNAL_INSUFFICIENT")
        dm = json.loads((OUT_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(dm["total_probes"], 50)


if __name__ == "__main__":
    unittest.main()
