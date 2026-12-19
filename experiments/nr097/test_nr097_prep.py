"""NR-097 Preparation & Supervision Tests (No training, no optimizer.step())."""
import json
import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr081"))
from copy_supervision import compute_copy_gate_and_attention_loss

manifest = json.loads((PROJECT_ROOT / "data" / "sft" / "nr097" / "dataset_manifest.json").read_text(encoding="utf-8"))
assert manifest["train"] == 8000 and manifest["validation"] == 1000 and manifest["test"] == 1000

p_final = torch.full((1, 4, 32), 1.0 / 32, requires_grad=True)
p_gen = torch.full((1, 4, 1), 0.5, requires_grad=True)
attn = torch.full((1, 4, 3), 1.0 / 3.0, requires_grad=True)
tot, _ = compute_copy_gate_and_attention_loss(p_final, p_gen, attn, torch.tensor([[-100, 10, 25, 1]]), torch.tensor([[10, 11, 10]]), torch.tensor([[True, True, True]]))
tot.backward()
assert torch.isfinite(tot) and p_gen.grad is not None and attn.grad is not None
print("NR097_PREP_TESTS: PASS")
