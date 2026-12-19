"""NR-092 Evaluation Runner Synthetic Integration Tests (No real training)."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_nr092 import evaluate_all_checkpoints
from select_nr092_checkpoint import EXPECTED_SUITE_VERSION


def main():
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ep1 = td_p / "chakr_38m_nr092_ep1.pt"
        ep2 = td_p / "chakr_38m_nr092_ep2.pt"
        ep3 = td_p / "chakr_38m_nr092_ep3.pt"
        ep1.write_bytes(b"ep1")
        ep2.write_bytes(b"ep2")
        ep3.write_bytes(b"ep3")

        def mock_eval(ckpt_p: Path, sha: str):
            if ckpt_p.name.endswith("ep1.pt"):
                raise RuntimeError("simulated eval exception")
            if ckpt_p.name.endswith("ep2.pt"):
                return {
                    "checkpoint_path": str(ckpt_p), "ckpt_sha256": sha,
                    "suite_version": EXPECTED_SUITE_VERSION, "factstore_enabled": False,
                    "locked_200": 162, "nr083_100": 52, "nr086_phrasing": 22, "val_loss": 0.12,
                }
            return {
                "checkpoint_path": str(ckpt_p), "ckpt_sha256": sha,
                "suite_version": EXPECTED_SUITE_VERSION, "factstore_enabled": False,
                "locked_200": 165, "nr083_100": 54, "nr086_phrasing": 26, "val_loss": 0.10,
            }

        out_json = td_p / "res.json"
        rep = evaluate_all_checkpoints(td_p, eval_fn=mock_eval, out_json=out_json)
        assert len(rep["errors"]) == 1
        assert len(rep["candidates"]) == 2
        assert rep["selected_best"] is not None
        assert rep["selected_best"]["checkpoint_path"].endswith("ep3.pt")
        assert ep1.read_bytes() == b"ep1" and ep2.read_bytes() == b"ep2" and ep3.read_bytes() == b"ep3"
    print("NR092_EVAL_RUNNER_TESTS: PASS")


if __name__ == "__main__":
    main()
