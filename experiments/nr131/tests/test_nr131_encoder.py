"""Unit tests for NR-131 corrected supervision encoder."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT / "experiments" / "nr131"))
sys.path.insert(0, str(ROOT / "experiments" / "nr102"))
sys.path.insert(0, str(PKG_DIR))

from corrected_encoder import collate_batch_corrected, encode_record_corrected
from tokenization_chakrview import load_tokenizer_artifacts
from train_nr102 import collate_batch as old_collate_batch


class TestNR131Encoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]

    def test_eos_is_1_in_corrected_and_0_in_old(self):
        rec = {"serialized_prompt": "User: My token is AX-1111.\nUser: What is my token?\nAssistant:", "target_response": "AX-1111", "gate_mode": "copy"}
        item = encode_record_corrected(rec, self.tok)
        _, _, old_gt = old_collate_batch([item], "cpu")
        _, _, new_gt = collate_batch_corrected([item], "cpu")
        L = len(item[0])
        self.assertEqual(float(old_gt[0, L - 2].item()), 0.0)  # Old bug
        self.assertEqual(float(new_gt[0, L - 2].item()), 1.0)  # Fixed
        self.assertEqual(float(new_gt[0, item[1] - 1].item()), 0.0)  # Copy token


if __name__ == "__main__":
    unittest.main()
