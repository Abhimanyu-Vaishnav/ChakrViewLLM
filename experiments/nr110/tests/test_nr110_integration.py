"""NR-110 Integration & Dry-Run Unit Tests (0 Optimizer Steps)."""
import hashlib
import json
import sys
import unittest
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "nr110"))
from relevance_gate import ExperimentalRelevanceGate, compute_relevance_loss


class TestNR110Integration(unittest.TestCase):
    def test_param_count_and_shapes(self):
        gate = ExperimentalRelevanceGate(hidden_size=512)
        self.assertEqual(sum(p.numel() for p in gate.parameters()), 1025)
        dec = torch.randn(4, 512)
        enc = torch.randn(4, 32, 512)
        attn = F.softmax(torch.randn(4, 32), dim=-1)
        rel_prob, norm_attn = gate(dec, enc, attn)
        self.assertEqual(rel_prob.shape, (4, 32))
        self.assertEqual(norm_attn.shape, (4, 32))

    def test_all_masked_row_no_nan(self):
        gate = ExperimentalRelevanceGate(hidden_size=512)
        dec = torch.randn(2, 512)
        enc = torch.randn(2, 8, 512)
        attn = F.softmax(torch.randn(2, 8), dim=-1)
        src_mask = torch.tensor([[False]*8, [True]*8])
        _, norm_attn = gate(dec, enc, attn, src_mask=src_mask)
        self.assertFalse(torch.isnan(norm_attn).any())
        self.assertEqual(float(norm_attn[0].sum().item()), 0.0)

    def test_relevance_loss_and_gradients(self):
        gate = ExperimentalRelevanceGate(hidden_size=512)
        dec = torch.randn(2, 512)
        enc = torch.randn(2, 8, 512)
        attn = F.softmax(torch.randn(2, 8), dim=-1)
        rel_prob, _ = gate(dec, enc, attn)
        targets = torch.tensor([[1.0, 0.0, -1.0, -1.0, 1.0, 0.0, -1.0, -1.0], [-1.0]*8])
        loss, pos_l, neg_l = compute_relevance_loss(rel_prob, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in gate.parameters()))

    def test_empty_supervision_safe(self):
        rel_prob = torch.tensor([[0.5, 0.5]], requires_grad=True)
        targets = torch.tensor([[-1.0, -1.0]])
        loss, pos_l, neg_l = compute_relevance_loss(rel_prob, targets)
        self.assertEqual(float(loss.item()), 0.0)
        self.assertEqual(pos_l, 0.0)
        self.assertEqual(neg_l, 0.0)


if __name__ == "__main__":
    unittest.main()
