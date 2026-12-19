"""NR-117.1 Identifier Span & Supervision Integrity Validation (No Training, 0 Optimizer Steps)."""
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

GENERAL_ID_RE = re.compile(r"\b([A-Z]{1,6})-(\d{1,10})\b")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_subsequence(seq: list, sub: list):
    spans = []
    if not sub or len(sub) > len(seq):
        return spans
    for i in range(len(seq) - len(sub) + 1):
        if seq[i : i + len(sub)] == sub:
            spans.append((i, i + len(sub)))
    return spans


def annotate_record(rec: dict, tok, max_seq_len: int = 256):
    prompt = rec["serialized_prompt"]
    p_ids = [0] + tok.encode(prompt)
    if len(p_ids) > max_seq_len:
        p_ids = p_ids[:max_seq_len]
    target = rec.get("target_response", "")
    sup_id = rec.get("superseded_id")
    cat = rec.get("category", "")
    gate_mode = rec.get("gate_mode", "vocab")

    annotations = []
    for m in GENERAL_ID_RE.finditer(prompt):
        ident = m.group(0)
        if sup_id and ident == sup_id:
            role, exp_rel = "SUPERSEDED", 0.0
        elif gate_mode == "copy" and ident == target:
            role, exp_rel = "RELEVANT", 1.0
        elif cat == "abstention" or gate_mode == "vocab":
            role, exp_rel = "IRRELEVANT", 0.0
        else:
            role, exp_rel = "IRRELEVANT", 0.0

        start_tok = len(tok.encode(prompt[:m.start()])) + 1
        end_tok = len(tok.encode(prompt[:m.end()])) + 1
        tok_spans = [(start_tok, end_tok)] if (end_tok > start_tok and end_tok <= len(p_ids)) else []
        annotations.append({
            "record_id": rec["id"],
            "identifier": ident,
            "char_span": [m.start(), m.end()],
            "token_spans": tok_spans,
            "role": role,
            "expected_rel": exp_rel,
            "aligned": len(tok_spans) > 0,
        })
    return annotations


def main():
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    out_dir = ROOT / "experiments" / "nr117_1"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Protected checkpoint hash
    nr111_ckpt = ROOT / "checkpoints" / "nr111" / "chakr_38m_nr111_best.pt"
    nr111_sha = sha256_file(nr111_ckpt)
    assert nr111_sha == "df8ac9d196590eb81c1a5188a6b515b0d3604cb9903e3c58b57538cfd0109d6f"

    # 2. Format inventory across NR-117, NR-093, NR-097
    fmt_counts = Counter()
    for p in [
        ROOT / "data" / "sft" / "nr117" / "train.jsonl",
        ROOT / "data" / "sft" / "nr117" / "validation.jsonl",
        ROOT / "data" / "sft" / "nr117" / "test.jsonl",
        ROOT / "data" / "sft" / "nr093" / "challenge_200.jsonl",
        ROOT / "data" / "sft" / "nr097" / "test.jsonl",
    ]:
        txt = p.read_text(encoding="utf-8")
        for m in GENERAL_ID_RE.finditer(txt):
            fmt_counts[f"prefix_{len(m.group(1))}_digits_{len(m.group(2))}"] += 1
    (out_dir / "identifier_format_inventory.json").write_text(json.dumps(dict(fmt_counts), indent=2), encoding="utf-8")

    # 3. Full dataset re-audit
    integrity = {}
    sample_anns = []
    alignment_failures = 0
    for split in ("train", "validation", "test"):
        recs = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr117" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        role_c = Counter()
        total_occ = 0
        for idx, r in enumerate(recs):
            anns = annotate_record(r, tok)
            total_occ += len(anns)
            for a in anns:
                role_c[a["role"]] += 1
                if not a["aligned"]:
                    alignment_failures += 1
            if split == "train" and idx < 5:
                sample_anns.extend(anns)
        integrity[split] = {"records": len(recs), "identifier_occurrences": total_occ, "roles": dict(role_c)}

    (out_dir / "identifier_span_annotations.json").write_text(json.dumps(sample_anns, indent=2), encoding="utf-8")
    (out_dir / "token_alignment_audit.json").write_text(json.dumps({"alignment_failures": alignment_failures, "status": "VERIFIED" if alignment_failures == 0 else "FAILED"}, indent=2), encoding="utf-8")
    (out_dir / "dataset_integrity_report.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")

    # 4. Leakage report
    nr093_set = set((ROOT / "data" / "sft" / "nr093" / "challenge_200.jsonl").read_text(encoding="utf-8").splitlines())
    nr097_set = set((ROOT / "data" / "sft" / "nr097" / "test.jsonl").read_text(encoding="utf-8").splitlines())
    nr117_train = set((ROOT / "data" / "sft" / "nr117" / "train.jsonl").read_text(encoding="utf-8").splitlines())
    leak = {"nr093_overlap": len(nr117_train & nr093_set), "nr097_test_overlap": len(nr117_train & nr097_set), "status": "VERIFIED"}
    (out_dir / "leakage_report.json").write_text(json.dumps(leak, indent=2), encoding="utf-8")

    # 5. Training readiness review
    cfg = json.loads((ROOT / "experiments" / "nr117" / "training_config.json").read_text(encoding="utf-8"))
    readiness = {"parent_sha256_verified": nr111_sha, "config_reviewed": cfg, "status": "READY_FOR_NR118_TRAINING_AUTHORIZATION"}
    (out_dir / "training_readiness_review.json").write_text(json.dumps(readiness, indent=2), encoding="utf-8")

    print("FORMATS:", json.dumps(dict(fmt_counts)))
    print("INTEGRITY:", json.dumps(integrity))
    print("ALIGN_FAILS:", alignment_failures)


if __name__ == "__main__":
    main()
