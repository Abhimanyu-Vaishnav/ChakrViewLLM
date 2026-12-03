"""Unit tests for NR-100 canonical evaluator."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "nr100"))

from scoring import score_case
from validate_inputs import assert_factstore_disabled


class TestNR100Canonical(unittest.TestCase):
    def test_factstore_disabled_assertion(self):
        with self.assertRaises(RuntimeError):
            assert_factstore_disabled({"factstore_enabled": True, "deterministic_retrieval_enabled": False})
        assert_factstore_disabled({"factstore_enabled": False, "deterministic_retrieval_enabled": False})

    def test_natural_conv_scoring(self):
        res = score_case("natural_conv", None, "Hello! How can I help?")
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["metric_type"], "structural_natural_conv")

        res_short = score_case("natural_conv", None, "a")
        self.assertEqual(res_short["status"], "FAIL")

    def test_abstention_scoring(self):
        res = score_case("abstention", "ABSTAIN", "I'm not sure, that wasn't provided.")
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["metric_type"], "abstention_keyword")

        res_fail = score_case("abstention", "ABSTAIN", "WD-1234")
        self.assertEqual(res_fail["status"], "FAIL")

    def test_exact_copy_correction_multi_entity(self):
        for cat in ("immediate_copy", "correction", "multi_entity", "delayed_recall"):
            ok = score_case(cat, "WD-1241", "Your vault is WD-1241.")
            self.assertEqual(ok["status"], "PASS")
            self.assertEqual(ok["metric_type"], "exact_match")

            miss = score_case(cat, "WD-1241", "Your vault is CR-9999.")
            self.assertEqual(miss["status"], "FAIL")

    def test_invalid_records(self):
        gen_err = score_case("immediate_copy", "WD-1241", None)
        self.assertEqual(gen_err["status"], "INVALID")
        self.assertEqual(gen_err["failure_type"], "generation_error")

        empty_exp = score_case("immediate_copy", "", "WD-1241")
        self.assertEqual(empty_exp["status"], "INVALID")
        self.assertEqual(empty_exp["failure_type"], "empty_expected")


if __name__ == "__main__":
    unittest.main()
