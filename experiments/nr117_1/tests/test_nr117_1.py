"""NR-117.1 Unit Tests: General Identifier Formats (4-digit & 7-digit), Alignment, and Semantics."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT / "experiments" / "nr117_1"))
sys.path.insert(0, str(PKG_DIR))

from tokenization_chakrview import load_tokenizer_artifacts
from validate_nr117_1 import annotate_record


class TestNR117_1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]

    def test_seven_digit_and_four_digit_identifiers(self):
        rec = {
            "id": "T-7DIG",
            "category": "abstention",
            "serialized_prompt": "User: My code is HZZ-9034222 and badge is CR-4821\nUser: What is my vault?\nAssistant:",
            "target_response": "I don't know",
            "gate_mode": "vocab",
        }
        anns = annotate_record(rec, self.tok)
        ids = [a["identifier"] for a in anns]
        self.assertIn("HZZ-9034222", ids)
        self.assertIn("CR-4821", ids)
        self.assertTrue(all(a["role"] == "IRRELEVANT" and a["expected_rel"] == 0.0 and a["aligned"] for a in anns))


if __name__ == "__main__":
    unittest.main()
