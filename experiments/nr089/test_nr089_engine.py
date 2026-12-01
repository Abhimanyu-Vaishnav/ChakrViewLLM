"""NR-089 Phase E.2: Automated Engine Unit Tests (No real model training)."""
import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr081"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from copy_supervision import compute_copy_gate_and_attention_loss
from nr089_config import NR089_CONFIG
from train_nr089 import encode_records


def test_loss_and_config():
    assert NR089_CONFIG["lambda_gate"] == 0.5
    assert NR089_CONFIG["lambda_attn"] == 0.5
    p_final = torch.full((1, 4, 32), 1.0 / 32, requires_grad=True)
    p_gen = torch.full((1, 4, 1), 0.5, requires_grad=True)
    attn = torch.full((1, 4, 3), 1.0 / 3.0, requires_grad=True)
    src = torch.tensor([[10, 11, 10]])
    mask = torch.tensor([[True, True, True]])
    lbl = torch.tensor([[-100, 10, 25, 1]])
    tot, info = compute_copy_gate_and_attention_loss(p_final, p_gen, attn, lbl, src, mask, lambda_gate=0.5, lambda_attn=0.5)
    tot.backward()
    assert torch.isfinite(tot) and p_gen.grad is not None and attn.grad is not None
    print("NR089_ENGINE_TESTS: PASS")


if __name__ == "__main__":
    test_loss_and_config()
