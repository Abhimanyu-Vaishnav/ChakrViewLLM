"""NR-117 Unit Tests: Corrected Abstention Supervision, Superseded/Relevant Spans, and Padding."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT / "experiments" / "nr117"))
sys.path.insert(0, str(PKG_DIR))

from prepare_nr117 import encode_record_nr117
from tokenization_chakrview import load_tokenizer_artifacts


class TestNR117Supervision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]

    def test_abstention_single_and_multi_irrelevant_ids(self):
        rec = {
            "category": "abstention",
            "serialized_prompt": "User: My badge is CR-4821 and permit is HZ-9034.\nUser: What is my vault?\nAssistant:",
            "target_response": "I don't know; that wasn't provided.",
            "gate_mode": "vocab",
        }
        _, _, g_val, rt = encode_record_nr117(rec, self.tok)
        self.assertEqual(g_val, 1.0)
        self.assertGreater(rt.count(0.0), 0)
        self.assertEqual(rt.count(1.0), 0)

    def test_correction_superseded_and_replacement(self):
        rec = {
            "category": "correction",
            "serialized_prompt": "User: My token is AX-1111\nAssistant: Ok.\nUser: Update to BK-2222\nUser: What is my token?\nAssistant:",
            "target_response": "BK-2222",
            "gate_mode": "copy",
            "superseded_id": "AX-1111",
        }
        _, _, g_val, rt = encode_record_nr117(rec, self.tok)
        self.assertEqual(g_val, 0.0)
        self.assertGreater(rt.count(0.0), 0)
        self.assertGreater(rt.count(1.0), 0)


if __name__ == "__main__":
    unittest.main()
