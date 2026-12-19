"""NR-068 Phase 6: Real Integration Tests Exercising audit_pipeline.py."""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr068"))
from audit_pipeline import audit_corpus_dir, audit_sft_dataset, classify_license_evidence, load_tokenizer_artifacts


def main():
    tok, _ = load_tokenizer_artifacts(str(PROJECT_ROOT / "data" / "experiments" / "vocab_4096"))
    results = {}

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)

        # 1. Corpus defects: token mismatch, hash mismatch, duplicate ID, malformed JSONL, pairwise overlap
        cdir = tdir / "corpus"
        cdir.mkdir()
        txt = "Hello world test sentence."
        real_toks = len(tok.encode(txt))
        real_hash = hashlib.sha256(txt.encode("utf-8")).hexdigest()

        (cdir / "c_train.jsonl").write_text(
            json.dumps({"id": "d1", "text": txt, "actual_token_count": real_toks + 5, "sha256": "badhash"}) + "\n"
            + json.dumps({"id": "d1", "text": txt, "actual_token_count": real_toks, "sha256": real_hash}) + "\n"
            + "{malformed_json\n",
            encoding="utf-8"
        )
        (cdir / "c_val.jsonl").write_text(
            json.dumps({"id": "d1", "text": txt, "actual_token_count": real_toks, "sha256": real_hash}) + "\n",
            encoding="utf-8"
        )
        (cdir / "c_test.jsonl").write_text("", encoding="utf-8")

        cres, _ = audit_corpus_dir("TestCorpus", cdir, "c", tok)
        assert cres["token_mismatches"] == 1, f"Expected 1 token mismatch, got {cres}"
        assert cres["hash_mismatches"] == 1, f"Expected 1 hash mismatch, got {cres}"
        assert cres["duplicate_ids"] >= 1, f"Expected dup ID, got {cres}"
        assert cres["malformed"] == 1, f"Expected 1 malformed, got {cres}"
        assert cres["pairwise_overlap"]["train_vs_val_hash"] == 1, f"Expected pairwise overlap, got {cres}"
        results["corpus_defect_detection"] = "PASS"

        # 2. SFT defects: invalid role ordering, empty assistant answer, pairwise overlap
        sdir = tdir / "sft"
        sdir.mkdir()
        (sdir / "s_train.jsonl").write_text(
            json.dumps({"id": "s1", "family_id": "f1", "language": "en", "turn_category": "genuine_single_turn",
                        "turns": [{"role": "assistant", "content": "hi"}, {"role": "user", "content": "ok"}]}) + "\n"
            + json.dumps({"id": "s2", "family_id": "f2", "language": "en", "turn_category": "genuine_single_turn",
                          "turns": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "  "}]}) + "\n",
            encoding="utf-8"
        )
        (sdir / "s_val.jsonl").write_text(
            json.dumps({"id": "s3", "family_id": "f1", "language": "en", "turn_category": "genuine_single_turn",
                        "turns": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "  "}]}) + "\n",
            encoding="utf-8"
        )
        (sdir / "s_test.jsonl").write_text("", encoding="utf-8")

        sres = audit_sft_dataset(sdir, "s")
        assert sres["role_errors"] == 1, f"Expected 1 role error, got {sres}"
        assert sres["empty_errors"] == 2, f"Expected 2 empty errors, got {sres}"
        assert sres["pairwise_leakage"]["train_vs_val_family"] == 1, f"Expected family overlap, got {sres}"
        results["sft_defect_detection"] = "PASS"

        # 3. License evidence defects
        assert classify_license_evidence({"license_identifier": "CC BY-SA 4.0"})["classification"] == "LICENSE_REQUIRES_REVIEW"
        assert classify_license_evidence({"license_identifier": "CC BY-SA 4.0", "license_url": "https://creativecommons.org/licenses/by-sa/4.0/"})["classification"] == "LICENSE_REQUIRES_REVIEW"
        assert classify_license_evidence({
            "source_url": "https://en.wikipedia.org/wiki/Logic",
            "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
            "license_identifier": "CC BY-SA 4.0",
            "pageid": 12345,
            "revid": 67890,
            "attribution_text": "Wikipedia contributors",
            "retrieval_timestamp": "2026-11-30T00:00:00Z",
        })["classification"] == "VERIFIED_LICENSE"
        results["license_evidence_detection"] = "PASS"

    (PROJECT_ROOT / "reports" / "nr068" / "NR068_INTEGRATION_TEST_RESULTS.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print("ALL REAL INTEGRATION TESTS PASSED:", results)


if __name__ == "__main__":
    main()
