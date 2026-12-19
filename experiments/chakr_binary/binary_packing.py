"""NR-116 ChakrBinary: Deterministic Bit Packing & Unpacking (8 weights per uint8)."""
import torch


def pack_bits(signs: torch.Tensor) -> torch.Tensor:
    """Pack {-1, +1} tensor (last dim divisible by 8) into uint8."""
    bits = (signs > 0).to(torch.uint8).reshape(-1, 8)
    shifts = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.uint8, device=bits.device)
    packed = (bits << shifts).sum(dim=1).to(torch.uint8)
    return packed


def unpack_bits(packed: torch.Tensor, num_elements: int) -> torch.Tensor:
    """Unpack uint8 tensor back into {-1.0, +1.0}."""
    shifts = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.uint8, device=packed.device)
    bits = (packed.unsqueeze(1) >> shifts) & 1
    signs = torch.where(bits.reshape(-1)[:num_elements] > 0, 1.0, -1.0)
    return signs
