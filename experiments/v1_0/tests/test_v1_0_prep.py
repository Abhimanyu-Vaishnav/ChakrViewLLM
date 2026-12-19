"""Unit tests for ChakrView v1.0 preparation."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT / "experiments" / "v1_0"))
sys.path.insert(0, str(PKG_DIR))

from modeling_chakrgenesis import ChakrGenesis38M, Genesis38MConfig
from train_v1_0 import load_backbone_from_nr097


class TestV1_0Prep(unittest.TestCase):
    def test_load_backbone_from_nr097(self):
        model = ChakrGenesis38M(Genesis38MConfig())
        load_backbone_from_nr097(model, ROOT / "checkpoints" / "nr097" / "chakr_38m_nr097_best.pt", "cpu")


if __name__ == "__main__":
    unittest.main()
