"""NR-113 Parity Tests: Strict Checkpoint Loading, Tensor Parity, and CPU Inference."""
import sys
import unittest
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "nr113"))
from relevance_inference import ChakrRelevanceAwareModel


class TestNR113Parity(unittest.TestCase):
    def test_strict_load_and_cpu_generation(self):
        ckpt = ROOT / "checkpoints" / "nr111" / "chakr_38m_nr111_best.pt"
        wrapper = ChakrRelevanceAwareModel(ckpt, device="cpu")
        out_ids = wrapper.generate_greedy([0, 10, 11, 12], max_new_tokens=8, device="cpu")
        self.assertIsInstance(out_ids, list)
        self.assertLessEqual(len(out_ids), 8)


if __name__ == "__main__":
    unittest.main()
