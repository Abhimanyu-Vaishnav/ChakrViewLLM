"""Unit tests for NR-116 ChakrBinary prototype."""
import sys
import unittest
from pathlib import Path
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "chakr_binary"))

from binary_linear import BinaryLinear
from binary_packing import pack_bits, unpack_bits
from binary_quantization import quantize_binary_groupwise


class TestChakrBinary(unittest.TestCase):
    def test_pack_unpack_exact_recovery(self):
        w = torch.randn(300, 500)
        signs, _, _, _ = quantize_binary_groupwise(w, 128)
        packed = pack_bits(signs)
        unpacked = unpack_bits(packed, signs.numel()).view_as(signs)
        self.assertTrue(torch.equal(signs, unpacked))

    def test_zero_tensor_and_binary_linear(self):
        lin = nn.Linear(128, 64, bias=False)
        blin = BinaryLinear.from_linear(lin)
        x = torch.randn(2, 128)
        y = blin(x)
        self.assertEqual(y.shape, (2, 64))
        self.assertFalse(torch.isnan(y).any())


if __name__ == "__main__":
    unittest.main()
