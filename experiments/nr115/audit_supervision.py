"""NR-115 Token-Level Abstention Supervision Audit (No Training, 0 Optimizer Steps)."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "nr111"))

from tokenization_chakrview import load_tokenizer_artifacts
from train_nr111 import encode_record


def main():
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    train_recs = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr110" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    by_cat = {}
    samples = []
    for cat in ("abstention", "correction", "immediate_copy", "delayed_recall", "multi_entity"):
        subset = [r for r in train_recs if r.get("category") == cat]
        pos_cnt, neg_cnt, ign_cnt = 0, 0, 0
        for r in subset:
            full, p_len, g_val, r_tgt = encode_record(r, tok, 256)
            c = Counter(r_tgt)
            pos_cnt += c[1.0]
            neg_cnt += c[0.0]
            ign_cnt += c[-1.0]
        by_cat[cat] = {"records": len(subset), "rel_pos_tokens": pos_cnt, "rel_neg_tokens": neg_cnt, "rel_ignored_tokens": ign_cnt}
        if subset:
            full, p_len, g_val, r_tgt = encode_record(subset[0], tok, 256)
            samples.append({
                "id": subset[0].get("id"),
                "category": cat,
                "gate_mode": subset[0].get("gate_mode"),
                "gate_target": g_val,
                "prompt_len": p_len,
                "total_len": len(full),
                "rel_counts": dict(Counter(r_tgt)),
            })

    out_dir = ROOT / "experiments" / "nr115"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "token_level_targets.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    (out_dir / "supervision_diagnostics.json").write_text(json.dumps(by_cat, indent=2), encoding="utf-8")
    print(json.dumps(by_cat, indent=2))


if __name__ == "__main__":
    main()
