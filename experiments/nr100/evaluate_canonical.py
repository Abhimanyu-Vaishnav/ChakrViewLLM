"""NR-100 Canonical Neural-Only Cross-Checkpoint Evaluator."""
import csv
import gc
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "nr079"))
sys.path.insert(0, str(ROOT / "experiments" / "nr100"))

from conversation_manager import ConversationManager
from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel
from tokenization_chakrview import load_tokenizer_artifacts

from scoring import score_case
from validate_inputs import assert_factstore_disabled, load_and_validate_jsonl, sha256_file, verify_checkpoint


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
    except Exception:
        return "unknown"


def build_prompt_ids_nr093(rec: Dict[str, Any], tok: Any) -> List[int]:
    mgr = ConversationManager(tok)
    for role, txt in rec["turns"]:
        mgr.add_turn(role, txt, extract_facts=False)
    return mgr.build_prompt_ids(include_summary=False)


def build_prompt_ids_nr097(rec: Dict[str, Any], tok: Any, bos_id: int = 0) -> List[int]:
    return [bos_id] + tok.encode(rec["serialized_prompt"])


def eval_suite(
    model: ChakrCopyAwareModel,
    tok: Any,
    records: List[Dict[str, Any]],
    suite_name: str,
    device: str,
    contract: Dict[str, Any],
) -> Dict[str, Any]:
    max_new = int(contract["max_new_tokens"])
    bos_id = int(contract["bos_token_id"])
    abs_kw = tuple(contract["abstention_keywords"])
    min_chars = int(contract["natural_conv_min_chars"])

    cases_out = []
    by_cat = defaultdict(lambda: {"pass": 0, "fail": 0, "invalid": 0, "total": 0})
    by_metric_type = defaultdict(lambda: {"pass": 0, "fail": 0, "invalid": 0, "total": 0})
    resp_lengths = []

    with torch.inference_mode():
        for rec in records:
            cid = rec["id"]
            cat = rec["category"]
            if suite_name == "nr093":
                pids = build_prompt_ids_nr093(rec, tok)
                expected = rec["expected"]
            else:
                pids = build_prompt_ids_nr097(rec, tok, bos_id=bos_id)
                expected = rec["target_response"]

            try:
                out_ids = model.generate_greedy(pids, max_new_tokens=max_new, device=device)
                raw_resp = tok.decode(out_ids).strip()
                gen_err = None
            except Exception as exc:
                raw_resp = None
                gen_err = str(exc)

            scored = score_case(cat, expected, raw_resp, abstention_keywords=abs_kw, natural_conv_min_chars=min_chars)
            status = scored["status"]
            mtype = scored["metric_type"]

            by_cat[cat]["total"] += 1
            by_cat[cat][status.lower()] += 1
            by_metric_type[mtype]["total"] += 1
            by_metric_type[mtype][status.lower()] += 1
            if raw_resp is not None:
                resp_lengths.append(len(raw_resp))

            cases_out.append({
                "id": cid,
                "category": cat,
                "expected": expected,
                "raw_response": raw_resp,
                "normalized_response": scored["normalized_response"],
                "status": status,
                "metric_type": mtype,
                "failure_type": scored["failure_type"],
                "generation_error": gen_err,
            })

    total = len(cases_out)
    passed = sum(1 for c in cases_out if c["status"] == "PASS")
    failed = sum(1 for c in cases_out if c["status"] == "FAIL")
    invalid = sum(1 for c in cases_out if c["status"] == "INVALID")
    sorted_lens = sorted(resp_lengths)
    mean_len = round(sum(sorted_lens) / len(sorted_lens), 2) if sorted_lens else 0.0
    median_len = sorted_lens[len(sorted_lens) // 2] if sorted_lens else 0

    return {
        "suite": suite_name,
        "total": total,
        "passed": passed,
        "failed": failed,
        "invalid": invalid,
        "accuracy_pct": round(100.0 * passed / total, 2) if total else 0.0,
        "mean_response_chars": mean_len,
        "median_response_chars": median_len,
        "by_category": dict(sorted(by_cat.items())),
        "by_metric_type": dict(sorted(by_metric_type.items())),
        "cases": cases_out,
    }


def main():
    t0 = time.time()
    contract_path = ROOT / "experiments" / "nr100" / "evaluation_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    assert_factstore_disabled(contract)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    cfg = Genesis38MConfig()

    # Verify checkpoints
    ckpt_hashes = {}
    for name, info in contract["checkpoints"].items():
        ckpt_hashes[name] = verify_checkpoint(ROOT / info["path"], info["expected_sha256"])

    # Load and validate datasets
    ds_093 = load_and_validate_jsonl(ROOT / "data" / "sft" / "nr093" / "challenge_200.jsonl", ["id", "category", "turns", "expected"])
    ds_097 = load_and_validate_jsonl(ROOT / "data" / "sft" / "nr097" / "test.jsonl", ["id", "category", "serialized_prompt", "target_response"])

    results_by_ckpt = {}
    peak_vram_mb = {}

    for name, info in contract["checkpoints"].items():
        ckpt_path = ROOT / info["path"]
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model = ChakrCopyAwareModel(cfg).to(device)
        st = torch.load(str(ckpt_path), map_location=device, weights_only=True)
        model.load_state_dict(st["model_state_dict"])
        model.eval()

        res_093 = eval_suite(model, tok, ds_093["records"], "nr093", device, contract)
        res_097 = eval_suite(model, tok, ds_097["records"], "nr097", device, contract)
        results_by_ckpt[name] = {"nr093": res_093, "nr097": res_097}

        if device == "cuda":
            peak_vram_mb[name] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    out_dir = ROOT / "reports" / "nr100"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Paired case-level comparison
    paired = {}
    for suite in ("nr093", "nr097"):
        c092 = results_by_ckpt["nr092_ep3"][suite]["cases"]
        c097 = results_by_ckpt["nr097_best"][suite]["cases"]
        paired_list = []
        for a, b in zip(c092, c097):
            paired_list.append({
                "id": a["id"],
                "category": a["category"],
                "expected": a["expected"],
                "nr092_raw": a["raw_response"],
                "nr092_status": a["status"],
                "nr097_raw": b["raw_response"],
                "nr097_status": b["status"],
                "delta": f"{a['status']}->{b['status']}",
            })
        paired[suite] = paired_list

    (out_dir / "NR100_CASE_LEVEL_RESULTS.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")

    # Artifact hashes
    hashes_out = {
        "git_commit": get_git_commit(),
        "contract_version": contract["contract_version"],
        "checkpoints": ckpt_hashes,
        "datasets": {
            "nr093_challenge_200": ds_093["sha256"],
            "nr097_test_1000": ds_097["sha256"],
        },
        "nr097_training_log": sha256_file(ROOT / "logs" / "nr097" / "NR097_TRAINING_LOG.jsonl"),
    }
    (out_dir / "NR100_ARTIFACT_HASHES.json").write_text(json.dumps(hashes_out, indent=2), encoding="utf-8")

    # Metrics CSV
    with (out_dir / "NR100_METRICS.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["checkpoint", "suite", "category", "passed", "failed", "invalid", "total", "accuracy_pct"])
        for ckpt_name, suites in results_by_ckpt.items():
            for sname, sdata in suites.items():
                w.writerow([ckpt_name, sname, "ALL", sdata["passed"], sdata["failed"], sdata["invalid"], sdata["total"], sdata["accuracy_pct"]])
                for cat, cdata in sdata["by_category"].items():
                    pct = round(100.0 * cdata["pass"] / cdata["total"], 2) if cdata["total"] else 0.0
                    w.writerow([ckpt_name, sname, cat, cdata["pass"], cdata["fail"], cdata["invalid"], cdata["total"], pct])

    # Execution summary (strip per-case list for compact summary)
    compact = {}
    for ckpt_name, suites in results_by_ckpt.items():
        compact[ckpt_name] = {}
        for sname, sdata in suites.items():
            compact[ckpt_name][sname] = {k: v for k, v in sdata.items() if k != "cases"}

    summary = {
        "contract_version": contract["contract_version"],
        "git_commit": get_git_commit(),
        "device": device,
        "peak_vram_mb": peak_vram_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "factstore_enabled": False,
        "results": compact,
    }
    (out_dir / "NR100_EXECUTION_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
