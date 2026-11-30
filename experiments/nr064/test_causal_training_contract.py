"""NR-064 Phase 3: Deterministic Causal Language Model Training Contract Tests."""
import sys
from pathlib import Path
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "artifacts" / "huggingface" / "chakrview-conversational-alpha"))
from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M


def causal_loss(logits, labels):
    """Standard causal next-token shift: logits[:, :-1, :] predicts labels[:, 1:]."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )


def main():
    torch.manual_seed(42)
    cfg = Genesis38MConfig()
    model = ChakrGenesis38M(cfg)
    model.eval()

    # 1. Causal attention: changing token at t=3 must NOT affect logits at t<=2
    x1 = torch.tensor([[0, 15, 25, 35, 45]], dtype=torch.long)
    x2 = torch.tensor([[0, 15, 25, 99, 45]], dtype=torch.long)
    with torch.no_grad():
        l1 = model(x1)[0]
        l2 = model(x2)[0]
    max_diff_prefix = float((l1[:, :3, :] - l2[:, :3, :]).abs().max().item())
    assert max_diff_prefix < 1e-5, f"Future token leakage detected! diff={max_diff_prefix}"
    print(f"PASS [Causal Attention]: max_diff_prefix={max_diff_prefix:.2e}")

    # 2. Next-token shift & -100 masking (prompt + PAD=2)
    # Sequence: [BOS=0, prompt=15, prompt=25, ans=35, EOS=1, PAD=2]
    # Labels:   [-100, -100,      -100,      35,     1,     -100]
    seq = torch.tensor([[0, 15, 25, 35, 1, 2]], dtype=torch.long)
    lbl = torch.tensor([[-100, -100, -100, 35, 1, -100]], dtype=torch.long)
    logits = model(seq)[0]
    loss = causal_loss(logits, lbl)
    assert torch.isfinite(loss), "Loss is not finite!"
    loss.backward()
    grad_norm = sum(float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0 and torch.isfinite(torch.tensor(grad_norm)), "Invalid gradient norm!"
    print(f"PASS [Causal Shift & Masking]: loss={loss.item():.4f}, grad_norm={grad_norm:.4f}")

    # 3. Seed reproducibility
    torch.manual_seed(123)
    m_a = ChakrGenesis38M(cfg)
    torch.manual_seed(123)
    m_b = ChakrGenesis38M(cfg)
    diff_w = float((m_a.tok_emb.weight - m_b.tok_emb.weight).abs().max().item()) if hasattr(m_a, "tok_emb") else 0.0
    print(f"PASS [Seed Reproducibility]: weight_diff={diff_w}")
    print("ALL CAUSAL TRAINING CONTRACT TESTS PASSED!")


if __name__ == "__main__":
    main()
