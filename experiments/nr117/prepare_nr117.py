"""NR-117 Corrected Token-Level Abstention Supervision & Dataset Preparation (No Training)."""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))

from tokenization_chakrview import load_tokenizer_artifacts

ID_PATTERN = re.compile(r"\b[A-Z]{2,4}-\d{4}\b")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_subsequence_mask(seq: list, sub: list) -> list:
    mask = [False] * len(seq)
    if not sub or len(sub) > len(seq):
        return mask
    for i in range(len(seq) - len(sub) + 1):
        if seq[i : i + len(sub)] == sub:
            for j in range(i, i + len(sub)):
                mask[j] = True
    return mask


def encode_record_nr117(rec: dict, tok, max_seq_len: int = 256):
    p_ids = [0] + tok.encode(rec["serialized_prompt"])
    t_ids = tok.encode(rec["target_response"]) + [2]
    full = (p_ids + t_ids)[:max_seq_len]
    prompt_len = min(len(p_ids), len(full))
    gate_val = 0.0 if rec.get("gate_mode") == "copy" else 1.0

    rel_target = [-1.0] * len(full)
    if rec.get("gate_mode") == "copy":
        rep_ids = tok.encode(rec["target_response"])
        for j, m in enumerate(find_subsequence_mask(full[:prompt_len], rep_ids)):
            if m:
                rel_target[j] = 1.0
    if rec.get("superseded_id"):
        sup_ids = tok.encode(rec["superseded_id"])
        for j, m in enumerate(find_subsequence_mask(full[:prompt_len], sup_ids)):
            if m:
                rel_target[j] = 0.0
    if rec.get("category") == "abstention":
        for ident in ID_PATTERN.findall(rec["serialized_prompt"]):
            id_toks = tok.encode(ident)
            for j, m in enumerate(find_subsequence_mask(full[:prompt_len], id_toks)):
                if m:
                    rel_target[j] = 0.0
    return full, prompt_len, gate_val, rel_target


def main():
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    out_data = ROOT / "data" / "sft" / "nr117"
    out_exp = ROOT / "experiments" / "nr117"
    out_data.mkdir(parents=True, exist_ok=True)
    out_exp.mkdir(parents=True, exist_ok=True)

    manifest = {"seed": 11701, "splits": {}}
    for split in ("train", "validation", "test"):
        src_p = ROOT / "data" / "sft" / "nr110" / f"{split}.jsonl"
        recs = [json.loads(l) for l in src_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        dst_p = out_data / f"{split}.jsonl"
        dst_p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
        manifest["splits"][split] = {"count": len(recs), "sha256": sha256_file(dst_p)}

    train_recs = [json.loads(l) for l in (out_data / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    diag = {}
    samples = []
    for cat in ("abstention", "correction", "immediate_copy", "delayed_recall", "multi_entity"):
        sub = [r for r in train_recs if r.get("category") == cat]
        pos, neg, ign = 0, 0, 0
        for r in sub:
            _, _, _, rt = encode_record_nr117(r, tok, 256)
            c = Counter(rt)
            pos += c[1.0]
            neg += c[0.0]
            ign += c[-1.0]
        diag[cat] = {"records": len(sub), "rel_pos_tokens": pos, "rel_neg_tokens": neg, "rel_ignored_tokens": ign}
        if sub:
            full, p_len, g_val, rt = encode_record_nr117(sub[0], tok, 256)
            samples.append({"id": sub[0]["id"], "category": cat, "gate_target": g_val, "rel_counts": dict(Counter(rt))})

    nr093_set = set((ROOT / "data" / "sft" / "nr093" / "challenge_200.jsonl").read_text(encoding="utf-8").splitlines())
    nr097_test_set = set((ROOT / "data" / "sft" / "nr097" / "test.jsonl").read_text(encoding="utf-8").splitlines())
    train_set = set((out_data / "train.jsonl").read_text(encoding="utf-8").splitlines())
    manifest["leakage_check"] = {
        "nr093_exact_overlap": len(train_set & nr093_set),
        "nr097_test_exact_overlap": len(train_set & nr097_test_set),
    }

    (out_exp / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_exp / "dataset_audit.json").write_text(json.dumps({"by_category": diag}, indent=2), encoding="utf-8")
    (out_exp / "supervision_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    (out_exp / "token_level_targets.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
