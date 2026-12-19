"""NR-108 Abstention Recovery Forensic Investigation (No Training)."""
import gc
import hashlib
import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "nr079"))
sys.path.insert(0, str(ROOT / "experiments" / "nr101"))

from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel
from tokenization_chakrview import load_tokenizer_artifacts
from pointer_diagnostics import trace_generation


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    cfg = Genesis38MConfig()

    ckpts = {
        "nr097_best": ROOT / "checkpoints" / "nr097" / "chakr_38m_nr097_best.pt",
        "nr105_best": ROOT / "checkpoints" / "nr105" / "chakr_38m_nr105_best.pt",
        "nr107_best": ROOT / "checkpoints" / "nr107" / "chakr_38m_nr107_best.pt",
    }
    hashes = {k: sha256_file(v) for k, v in ckpts.items()}

    test_recs = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr097" / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    abst_cases = [r for r in test_recs if r["category"] == "abstention"][:40]

    results = {}
    for name in ("nr097_best", "nr105_best", "nr107_best"):
        m = ChakrCopyAwareModel(cfg).to(device)
        m.load_state_dict(torch.load(str(ckpts[name]), map_location=device, weights_only=True)["model_state_dict"])
        m.eval()

        first_pg, mean_pg, passed, copied_wrong = [], [], 0, 0
        samples = []
        for idx, r in enumerate(abst_cases):
            pids = [0] + tok.encode(r["serialized_prompt"])
            tr = trace_generation(m, tok, pids, None, device)
            if tr["first_step_p_gen"] is not None:
                first_pg.append(tr["first_step_p_gen"])
            if tr["mean_p_gen"] is not None:
                mean_pg.append(tr["mean_p_gen"])
            ans = tr["raw_response"]
            ok = any(k in ans.lower() for k in ("don't know", "not sure", "no backup", "not provided"))
            if ok:
                passed += 1
            elif "-" in ans:
                copied_wrong += 1
            if idx < 3:
                samples.append({"id": r["id"], "raw": ans, "first_p_gen": tr["first_step_p_gen"]})

        results[name] = {
            "abstention_40_passed": passed,
            "copied_wrong_id": copied_wrong,
            "mean_first_p_gen": round(sum(first_pg) / len(first_pg), 4),
            "mean_p_gen": round(sum(mean_pg) / len(mean_pg), 4),
            "samples": samples,
        }
        del m
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    out = {"hashes": hashes, "abstention_diagnostics": results}
    (ROOT / "experiments" / "nr108" / "NR108_FORENSICS.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
