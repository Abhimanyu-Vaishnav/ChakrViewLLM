"""NR-107 Stage A Unit Tests: Dataset, Superseded Pointer Loss, Gate BCE, and Frozen Backbone."""
import json
import sys
import unittest
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "nr107"))
sys.path.insert(0, str(ROOT / "experiments" / "nr079"))
sys.path.insert(0, str(ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"))

from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel
from train_nr107 import compute_gate_bce_loss, compute_superseded_pointer_loss, verify_parent_checkpoint


class TestNR107StageA(unittest.TestCase):
    def test_superseded_pointer_loss(self):
        attn = torch.tensor([[0.1, 0.6, 0.3]], requires_grad=True)
        sup_mask = torch.tensor([[False, True, False]])
        loss = compute_superseded_pointer_loss(attn, sup_mask)
        self.assertAlmostEqual(float(loss.item()), 0.6, places=5)
        loss.backward()
        self.assertAlmostEqual(float(attn.grad[0, 0].item()), 0.0, places=5)
        self.assertAlmostEqual(float(attn.grad[0, 1].item()), 1.0, places=5)

    def test_gate_bce_loss_masking(self):
        p_gen = torch.tensor([[0.8], [0.2], [0.5]], requires_grad=True)
        targets = torch.tensor([0.0, 1.0, -1.0])
        loss = compute_gate_bce_loss(p_gen, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertAlmostEqual(float(p_gen.grad[2, 0].item()), 0.0, places=5)

    def test_frozen_backbone_dry_run(self):
        model = ChakrCopyAwareModel(Genesis38MConfig())
        for p in model.backbone.parameters():
            p.requires_grad = False
        for p in model.copy_head.parameters():
            p.requires_grad = True
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.assertGreater(trainable, 0)
        before = model.backbone.final_norm.weight.clone()
        opt = torch.optim.AdamW(model.copy_head.parameters(), lr=2e-5)
        dec = torch.randn(1, 512)
        enc = torch.randn(1, 4, 512)
        logits = torch.randn(1, 4096)
        src_ids = torch.tensor([[0, 10, 11, 2]])
        p_final, p_gen, copy_attn, _, _ = model.copy_head(dec, enc, logits, src_ids)
        loss = -torch.log(p_final[0, 11].clamp(min=1e-9)) + 0.25 * compute_gate_bce_loss(p_gen, torch.tensor([0.0]))
        loss.backward()
        opt.step()
        self.assertTrue(torch.equal(before, model.backbone.final_norm.weight))

    def test_parent_hash_and_manifest(self):
        cfg = json.loads((ROOT / "experiments" / "nr107" / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(verify_parent_checkpoint(cfg), cfg["parent_sha256"])
        m_path = ROOT / "data" / "sft" / "nr107" / "dataset_manifest.json"
        if m_path.exists():
            m = json.loads(m_path.read_text(encoding="utf-8"))
            self.assertEqual(m["leakage_check"]["nr093_exact_overlap"], 0)
            self.assertEqual(m["leakage_check"]["nr097_test_exact_overlap"], 0)


if __name__ == "__main__":
    unittest.main()
