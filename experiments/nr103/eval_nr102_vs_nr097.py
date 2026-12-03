"""NR-103 Phase 4: Canonical Evaluation of NR-102 Best vs NR-097 Best."""
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "nr079"))
sys.path.insert(0, str(ROOT / "experiments" / "nr100"))

from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel
from tokenization_chakrview import load_tokenizer_artifacts

from evaluate_canonical import eval_suite
from validate_inputs import load_and_validate_jsonl, sha256_file


def main():
    t0 = time.time()
    contract = json.loads((ROOT / "experiments" / "nr100" / "evaluation_contract.json").read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    cfg = Genesis38MConfig()

    ds_093 = load_and_validate_jsonl(ROOT / "data" / "sft" / "nr093" / "challenge_200.jsonl", ["id", "category", "turns", "expected"])
    ds_097 = load_and_validate_jsonl(ROOT / "data" / "sft" / "nr097" / "test.jsonl", ["id", "category", "serialized_prompt", "target_response"])

    ckpt_path = ROOT / "checkpoints" / "nr102" / "chakr_38m_nr102_best.pt"
    ckpt_sha = sha256_file(ckpt_path)

    model = ChakrCopyAwareModel(cfg).to(device)
    st = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    model.load_state_dict(st["model_state_dict"])
    model.eval()

    res_093 = eval_suite(model, tok, ds_093["records"], "nr093", device, contract)
    res_097 = eval_suite(model, tok, ds_097["records"], "nr097", device, contract)

    out_dir = ROOT / "reports" / "nr103"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "ckpt_path": "checkpoints/nr102/chakr_38m_nr102_best.pt",
        "ckpt_sha256": ckpt_sha,
        "epoch": st.get("epoch"),
        "val_loss": st.get("val_loss"),
        "device": device,
        "elapsed_sec": round(time.time() - t0, 2),
        "nr093": {k: v for k, v in res_093.items() if k != "cases"},
        "nr097": {k: v for k, v in res_097.items() if k != "cases"},
    }
    (out_dir / "NR103_NR102_EVAL_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
