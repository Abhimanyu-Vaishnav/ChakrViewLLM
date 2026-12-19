"""Unit tests for NR-123 preparation (0 optimizer steps)."""
import json
import sys
import unittest
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "nr079"))
sys.path.insert(0, str(ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"))

from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel


class TestNR123Prep(unittest.TestCase):
    def test_trainable_frozen_split_and_backward_only(self):
        model = ChakrCopyAwareModel(Genesis38MConfig())
        for name, p in model.named_parameters():
            p.requires_grad = ("backbone.layers.10." in name) or ("backbone.layers.11." in name) or ("copy_head." in name)

        before_frozen = model.backbone.layers[0].ffn.gate_proj.weight.clone()
        x = torch.randint(0, 100, (1, 8))
        out = model.backbone(x)
        logits = out[0] if isinstance(out, tuple) else out
        loss = logits.mean()
        loss.backward()
        self.assertIsNone(model.backbone.layers[0].ffn.gate_proj.weight.grad)
        self.assertIsNotNone(model.backbone.layers[11].ffn.gate_proj.weight.grad)
        self.assertTrue(torch.equal(before_frozen, model.backbone.layers[0].ffn.gate_proj.weight))

    def test_manifests_exist(self):
        out_dir = ROOT / "experiments" / "nr123"
        self.assertTrue((out_dir / "dataset_manifest.json").exists())
        self.assertTrue((out_dir / "trainable_parameter_audit.json").exists())


if __name__ == "__main__":
    unittest.main()
