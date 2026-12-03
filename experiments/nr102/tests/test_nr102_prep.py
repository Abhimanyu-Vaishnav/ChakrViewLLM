"""Unit tests for NR-102 preparation, gate BCE loss, and leakage checks."""
import json
import sys
import unittest
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "nr102"))

from train_nr102 import compute_gate_bce_loss, verify_parent_checkpoint


class TestNR102Prep(unittest.TestCase):
    def test_gate_bce_loss_gradients_and_mask(self):
        p_gen = torch.tensor([[0.9], [0.1], [0.5]], requires_grad=True)
        targets = torch.tensor([0.0, 1.0, -1.0])
        loss = compute_gate_bce_loss(p_gen, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(p_gen.grad)
        self.assertAlmostEqual(float(p_gen.grad[2, 0].item()), 0.0, places=5)

    def test_parent_checkpoint_hash(self):
        cfg = json.loads((ROOT / "experiments" / "nr102" / "config.json").read_text(encoding="utf-8"))
        actual = verify_parent_checkpoint(cfg)
        self.assertEqual(actual, cfg["parent_sha256"])

    def test_dataset_manifest_zero_leakage(self):
        manifest_path = ROOT / "data" / "sft" / "nr102" / "dataset_manifest.json"
        self.assertTrue(manifest_path.exists())
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(m["splits"]["train"]["count"], 2000)
        self.assertEqual(m["splits"]["validation"]["count"], 300)
        self.assertEqual(m["splits"]["test"]["count"], 300)
        self.assertEqual(m["leakage_check"]["nr093_exact_overlap"], 0)
        self.assertEqual(m["leakage_check"]["nr097_test_exact_overlap"], 0)


if __name__ == "__main__":
    unittest.main()
