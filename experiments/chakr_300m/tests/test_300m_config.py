"""Unit test for ChakrGenesis300M config."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "chakr_300m"))
from model_300m import build_300m_model


class TestChakr300M(unittest.TestCase):
    def test_param_count(self):
        m = build_300m_model()
        n = sum(p.numel() for p in m.parameters())
        self.assertGreater(n, 250_000_000)
        self.assertLess(n, 350_000_000)


if __name__ == "__main__":
    unittest.main()
