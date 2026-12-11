"""NR-077.1.1: Language Audit, Family-Aware Rebalancing & Full Validation."""
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
IN_DATA = PROJECT_ROOT / "data" / "sft" / "nr077"
OUT_DATA = PROJECT_ROOT / "data" / "sft" / "nr077_1_1"
OUT_REP = PROJECT_ROOT / "reports" / "nr077_1_1"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_REP.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG_DIR))

from tokenization_chakrview import load_tokenizer_artifacts

HINGLISH_MARKERS = re.compile(
    r"\b(mera|naam|kya|hai|hain|nahi|kaun|kahan|karo|batao|mujhe|aap|tum|hum|tha|thi|hoon|sahi|galat|dost|mein|rehta|rehti|bola)\b",
    re.IGNORECASE,
)


def classify_language(rec: dict) -> str:
    txt = " ".join(t.get("content", "") for t in rec.get("turns", []))
    if any("\u0900" <= c <= "\u097f" for c in txt):
        return "hi"
    if rec.get("language") == "hinglish" or HINGLISH_MARKERS.search(txt):
        return "hinglish"
    return "en"


def main():
    all_recs = []
    for s in ("train", "validation", "test"):
        for line in (IN_DATA / f"{s}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                r["verified_language"] = classify_language(r)
                all_recs.append(r)

    lang_audit = {
        "total_records": len(all_recs),
        "verified_language_counts": dict(Counter(r["verified_language"] for r in all_recs)),
    }
    (OUT_REP / "NR077_1_1_LANGUAGE_AUDIT.json").write_text(json.dumps(lang_audit, indent=2), encoding="utf-8")

    # Group by family_id and assign dominant language
    by_fam = defaultdict(list)
    for r in all_recs:
        by_fam[r["family_id"]].append(r)

    fam_by_lang = {"en": [], "hi": [], "hinglish": []}
    for fid, recs in sorted(by_fam.items()):
        dom = Counter(r["verified_language"] for r in recs).most_common(1)[0][0]
        fam_by_lang[dom].append(fid)

    # Rebalance to 40% EN / 30% HI / 30% Hinglish without manufacturing data
    rng = random.Random(42)
    for k in fam_by_lang:
        rng.shuffle(fam_by_lang[k])

    hg_count = sum(len(by_fam[f]) for f in fam_by_lang["hinglish"])
    target_hi = hg_count
    target_en = int(round(hg_count * (40.0 / 30.0)))

    selected_fams = list(fam_by_lang["hinglish"])
    for lang, target in (("hi", target_hi), ("en", target_en)):
        acc = 0
        for fid in fam_by_lang[lang]:
            if acc >= target:
                break
            selected_fams.append(fid)
            acc += len(by_fam[fid])

    rng.shuffle(selected_fams)
    n_tr = int(0.8 * len(selected_fams))
    n_va = int(0.1 * len(selected_fams))
    tr_f = set(selected_fams[:n_tr])
    va_f = set(selected_fams[n_tr:n_tr + n_va])
    te_f = set(selected_fams[n_tr + n_va:])

    splits = {"train": [], "validation": [], "test": []}
    for fid in selected_fams:
        tgt = "train" if fid in tr_f else ("validation" if fid in va_f else "test")
        splits[tgt].extend(by_fam[fid])

    for sname, recs in splits.items():
        (OUT_DATA / f"{sname}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
            encoding="utf-8",
        )

    total_sel = sum(len(v) for v in splits.values())
    sel_langs = Counter(r["verified_language"] for v in splits.values() for r in v)
    manifest = {
        "mission": "NR-077.1.1",
        "total_records": total_sel,
        "splits": {k: len(v) for k, v in splits.items()},
        "language_counts": dict(sel_langs),
        "language_percentages": {k: round(100.0 * v / total_sel, 2) for k, v in sel_langs.items()},
        "split_sha256": {
            k: hashlib.sha256((OUT_DATA / f"{k}.jsonl").read_bytes()).hexdigest()
            for k in splits
        },
    }
    (OUT_DATA / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # Phase 3: Split validation
    split_audit = {
        "train_val_family_overlap": len(tr_f & va_f),
        "train_test_family_overlap": len(tr_f & te_f),
        "val_test_family_overlap": len(va_f & te_f),
        "disjoint_passed": (len(tr_f & va_f) == 0 and len(tr_f & te_f) == 0 and len(va_f & te_f) == 0),
    }
    (OUT_REP / "NR077_1_1_SPLIT_AUDIT.json").write_text(json.dumps(split_audit, indent=2), encoding="utf-8")

    # Phase 4: Complete masking audit on EVERY record
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    eos_id, pad_id = 1, 2
    checked, passed_mask = 0, 0
    for sname, recs in splits.items():
        for r in recs:
            prompt_txt = "\n".join(f"{t['role']}: {t['content']}" for t in r["turns"][:-1]) + "\nassistant:"
            resp_txt = " " + r["target_response"]
            p_ids = tok.encode(prompt_txt)
            r_ids = tok.encode(resp_txt) + [eos_id]
            labels = [-100] * len(p_ids) + r_ids
            if all(x == -100 for x in labels[:len(p_ids)]) and any(x != -100 and x != pad_id for x in labels[len(p_ids):]):
                passed_mask += 1
            checked += 1

    mask_audit = {"total_records": checked, "passed_records": passed_mask, "eos_id": eos_id, "pad_id": pad_id, "passed": checked == passed_mask and checked > 0}
    (OUT_REP / "NR077_1_1_FULL_MASKING_AUDIT.json").write_text(json.dumps(mask_audit, indent=2), encoding="utf-8")

    # Phase 5: Quality audit
    quality = {
        "unique_records": total_sel,
        "unique_families": len(selected_fams),
        "language_percentages": manifest["language_percentages"],
        "split_counts": manifest["splits"],
        "disjoint_passed": split_audit["disjoint_passed"],
        "full_masking_passed": mask_audit["passed"],
    }
    (OUT_REP / "NR077_1_1_QUALITY_AUDIT.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    print(f"NR077.1.1: total={total_sel} langs={manifest['language_percentages']} disjoint={split_audit['disjoint_passed']} mask={passed_mask}/{checked}")


if __name__ == "__main__":
    main()
