"""NR-116 ChakrBinary: Experimental BinaryLinear (Dequantize-to-FP16-then-Multiply)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from binary_packing import pack_bits, unpack_bits
from binary_quantization import dequantize_binary_groupwise, quantize_binary_groupwise


class BinaryLinear(nn.Module):
    """Storage-compressed linear layer; expands to FP16 before matmul (NOT a native 1-bit kernel)."""

    def __init__(self, in_features: int, out_features: int, group_size: int = 128):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.register_buffer("packed_weights", torch.empty(0, dtype=torch.uint8))
        self.register_buffer("scales", torch.empty(0, dtype=torch.float16))
        self.pad = 0
        self.num_groups = 0

    @classmethod
    def from_linear(cls, linear: nn.Linear, group_size: int = 128) -> "BinaryLinear":
        layer = cls(linear.in_features, linear.out_features, group_size=group_size)
        signs, scales, _, pad = quantize_binary_groupwise(linear.weight.data, group_size=group_size)
        layer.packed_weights = pack_bits(signs)
        layer.scales = scales
        layer.pad = pad
        layer.num_groups = signs.shape[0]
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        signs = unpack_bits(self.packed_weights, self.num_groups * self.group_size).view(self.num_groups, self.group_size)
        w_deq = dequantize_binary_groupwise(signs, self.scales, (self.out_features, self.in_features), self.pad).to(x.dtype)
        return F.linear(x, w_deq)
