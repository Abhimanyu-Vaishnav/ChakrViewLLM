"""NR-105 Preflight Unit Tests: Frozen Backbone, Copy-Head Gradients, and EOS Gate Labels."""
import sys
import unittest
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "nr105"))
sys.path.insert(0, str(ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"))
sys.path.insert(0, str(ROOT / "experiments" / "nr079"))

from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel
from train_nr105 import collate_batch, compute_batch_loss


class TestNR105Preflight(unittest.TestCase):
    def test_eos_receives_vocab_gate_label(self):
        items = [([0, 10, 11, 12, 2], 3, 0.0)]
        inp, tgt, gtgt = collate_batch(items, "cpu")
        self.assertEqual(float(gtgt[0, 2].item()), 0.0)
        self.assertEqual(float(gtgt[0, 3].item()), 1.0)  # EOS [2] must be 1.0

    def test_frozen_backbone_and_copy_head_gradients(self):
        model = ChakrCopyAwareModel(Genesis38MConfig())
        for p in model.backbone.parameters():
            p.requires_grad = False
        for p in model.copy_head.parameters():
            p.requires_grad = True

        before = model.backbone.final_norm.weight.clone()
        opt = torch.optim.AdamW(model.copy_head.parameters(), lr=2e-5)
        inp, tgt, gtgt = collate_batch([([0, 10, 11, 12, 2], 3, 0.0)], "cpu")
        loss = compute_batch_loss(model, inp, tgt, gtgt, 0.25)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for p in model.copy_head.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
        opt.step()
        self.assertTrue(torch.equal(before, model.backbone.final_norm.weight))


if __name__ == "__main__":
    unittest.main()
