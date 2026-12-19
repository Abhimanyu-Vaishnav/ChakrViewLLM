"""NR-092 Final Pre-Training Safety Verification (No training, no optimizer.step())."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
DATA_DIR = PROJECT_ROOT / "data" / "sft" / "nr092"
OUT_DIR = PROJECT_ROOT / "reports" / "nr092"
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr079"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr081"))

from modeling_chakrgenesis import Genesis38MConfig
from tokenization_chakrview import load_tokenizer_artifacts
from nr079_model import ChakrCopyAwareModel
from copy_supervision import compute_copy_gate_and_attention_loss


def main():
    manifest = json.loads((OUT_DIR / "NR092_DATASET_MANIFEST.json").read_text(encoding="utf-8"))
    nr089_sha = hashlib.sha256((PROJECT_ROOT / manifest["init_ckpt"]).read_bytes()).hexdigest()
    sha_match = (nr089_sha == manifest["init_ckpt_sha256"])

    ckpt_072 = hashlib.sha256((PKG_DIR / "chakr_38m_nr072_v020.pt").read_bytes()).hexdigest()
    tok_sha = hashlib.sha256((PKG_DIR / "vocab_4096" / "vocab.json").read_bytes()).hexdigest()
    canon_ok = (ckpt_072 == "805db0c176fb199413e0147c93302026580e7fe4cbe59230add6779f486f6c5b") and (tok_sha == "db4d6119feddbcc08d0ca8c580965bfc2b6d9729aed741e83044181307e7218a")

    tr = [json.loads(l) for l in (DATA_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    va = [json.loads(l) for l in (DATA_DIR / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tr_cats = dict(Counter(r["category"] for r in tr))
    va_cats = dict(Counter(r["category"] for r in va))
    tv_overlap = len({r["serialized_prompt"] for r in tr} & {r["serialized_prompt"] for r in va})

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    model = ChakrCopyAwareModel(Genesis38MConfig()).to(device)
    model.load_state_dict(torch.load(str(PROJECT_ROOT / manifest["init_ckpt"]), map_location=device, weights_only=True)["model_state_dict"])
    params = sum(p.numel() for p in model.parameters())

    # Synthetic forward/backward without optimizer.step()
    p = [0] + tok.encode(tr[0]["serialized_prompt"])
    t = tok.encode(" " + tr[0]["target_response"]) + [1]
    seq = (p + t)[:256]
    lbl = ([-100] * len(p) + t)[:256]
    src = p[:256]
    x = torch.tensor([seq], dtype=torch.long, device=device)
    y = torch.tensor([lbl], dtype=torch.long, device=device)
    s = torch.tensor([src], dtype=torch.long, device=device)
    m = torch.tensor([[1 if (z != 0 and z != 2) else 0 for z in src]], dtype=torch.bool, device=device)
    pf, pg, ca = model(x, s, m)
    loss, _ = compute_copy_gate_and_attention_loss(pf, pg, ca, y, s, m, lambda_gate=0.5, lambda_attn=0.5)
    loss.backward()
    model.zero_grad(set_to_none=True)

    train_nr092_exists = (PROJECT_ROOT / "experiments" / "nr092" / "train_nr092.py").exists()
    print(f"SHA_MATCH={sha_match} CANON={canon_ok} PARAMS={params} TV_OVERLAP={tv_overlap} TRAIN_NR092={train_nr092_exists} DRY_LOSS={round(float(loss.item()),4)}")
    print(f"TR_CATS={tr_cats}")
    print(f"VA_CATS={va_cats}")


if __name__ == "__main__":
    main()
