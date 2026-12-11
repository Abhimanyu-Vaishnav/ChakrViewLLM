"""NR-116 ChakrBinary: Group-wise {-1, +1} Binary Quantization (Group Size 128)."""
import torch


def quantize_binary_groupwise(w: torch.Tensor, group_size: int = 128):
    """Quantize tensor into {-1, +1} signs and FP16 group scales."""
    orig_shape = w.shape
    flat = w.reshape(-1).float()
    pad = (group_size - (flat.numel() % group_size)) % group_size
    if pad > 0:
        flat = torch.cat([flat, torch.zeros(pad, device=flat.device, dtype=flat.dtype)])
    groups = flat.view(-1, group_size)
    scales = groups.abs().mean(dim=1, keepdim=True).to(torch.float16)
    signs = torch.where(groups >= 0, 1.0, -1.0)
    return signs, scales, orig_shape, pad


def dequantize_binary_groupwise(signs: torch.Tensor, scales: torch.Tensor, orig_shape, pad: int) -> torch.Tensor:
    deq = (signs.float() * scales.float()).reshape(-1)
    if pad > 0:
        deq = deq[:-pad]
    return deq.view(orig_shape)
