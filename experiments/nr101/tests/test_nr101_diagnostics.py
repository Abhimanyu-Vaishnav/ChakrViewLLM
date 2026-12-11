"""Unit tests for NR-101 diagnostic harness."""
import sys
import unittest
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "nr078_copy_arch"))
from pointer_copy_head import PointerCopyGateHead


class TestNR101Diagnostics(unittest.TestCase):
    def test_pointer_copy_head_shapes(self):
        head = PointerCopyGateHead(hidden_size=16, vocab_size=32)
        dec = torch.randn(1, 16)
        enc = torch.randn(1, 5, 16)
        logits = torch.randn(1, 32)
        src_ids = torch.tensor([[1, 5, 6, 7, 2]])
        src_mask = torch.tensor([[False, True, True, True, False]])
        p_final, p_gen, copy_attn, p_vocab, p_copy = head(dec, enc, logits, src_ids, src_mask=src_mask)
        self.assertEqual(p_final.shape, (1, 32))
        self.assertEqual(p_gen.shape, (1, 1))
        self.assertEqual(copy_attn.shape, (1, 5))
        self.assertAlmostEqual(float(copy_attn[0, 0].item()), 0.0, places=5)
        self.assertAlmostEqual(float(copy_attn[0, 4].item()), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
