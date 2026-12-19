"""Public inference smoke tests for ChakrView."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chakrview import ChakrViewSession, InferenceConfig


class TestPublicInference(unittest.TestCase):
    def test_load_and_multi_turn_reply(self):
        cfg = InferenceConfig(device="cpu")
        session = ChakrViewSession(cfg)
        self.assertEqual(session.reply(""), "")
        r1 = session.reply("Hello!")
        self.assertIsInstance(r1, str)
        self.assertGreater(len(r1), 0)
        session.reset()
        r2 = session.reply("My token is AX-4120.")
        self.assertIsInstance(r2, str)


if __name__ == "__main__":
    unittest.main()
