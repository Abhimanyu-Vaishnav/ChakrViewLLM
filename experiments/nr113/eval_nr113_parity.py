"""NR-113 Repaired Relevance-Aware Evaluation of NR-111 Best."""
import json
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "nr100"))
sys.path.insert(0, str(ROOT / "experiments" / "nr113"))

from tokenization_chakrview import load_tokenizer_artifacts
from evaluate_canonical import eval_suite
from validate_inputs import load_and_validate_jsonl, sha256_file
from relevance_inference import ChakrRelevanceAwareModel


def main():
    t0 = time.time()
    contract = json.loads((ROOT / "experiments" / "nr100" / "evaluation_contract.json").read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    ds_093 = load_and_validate_jsonl(ROOT / "data" / "sft" / "nr093" / "challenge_200.jsonl", ["id", "category", "turns", "expected"])
    ds_097 = load_and_validate_jsonl(ROOT / "data" / "sft" / "nr097" / "test.jsonl", ["id", "category", "serialized_prompt", "target_response"])

    ckpt_path = ROOT / "checkpoints" / "nr111" / "chakr_38m_nr111_best.pt"
    wrapper = ChakrRelevanceAwareModel(ckpt_path, device=device)

    res_093 = eval_suite(wrapper, tok, ds_093["records"], "nr093", device, contract)
    res_097 = eval_suite(wrapper, tok, ds_097["records"], "nr097", device, contract)

    out = {
        "ckpt_path": "checkpoints/nr111/chakr_38m_nr111_best.pt",
        "ckpt_sha256": sha256_file(ckpt_path),
        "inference_mode": "REPAIRED_RELEVANCE_AWARE",
        "device": device,
        "elapsed_sec": round(time.time() - t0, 2),
        "nr093": {k: v for k, v in res_093.items() if k != "cases"},
        "nr097": {k: v for k, v in res_097.items() if k != "cases"},
    }
    (ROOT / "experiments" / "nr113" / "NR113_PARITY_RESULTS.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
