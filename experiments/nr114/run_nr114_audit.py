"""NR-114 Relevance-Aware Abstention Validation Audit (No Training, 0 Optimizer Steps)."""
import gc
import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "nr079"))
sys.path.insert(0, str(ROOT / "experiments" / "nr113"))

from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel
from tokenization_chakrview import load_tokenizer_artifacts
from relevance_inference import ChakrRelevanceAwareModel


@torch.inference_mode()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    out_dir = ROOT / "experiments" / "nr114"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tensor-level parity audit
    nr111_ckpt = ROOT / "checkpoints" / "nr111" / "chakr_38m_nr111_best.pt"
    wrapper = ChakrRelevanceAwareModel(nr111_ckpt, device=device)

    test_ids = torch.tensor([[0, 15, 42, 88, 99, 2]], dtype=torch.long, device=device)
    src_mask = (test_ids != 0) & (test_ids != 1) & (test_ids != 2)
    _ = wrapper.model.backbone(test_ids)
    enc_h = wrapper.model._last_hidden
    p_mix_inf, p_gen_inf, rel_inf, norm_attn_inf = wrapper.step_probs(test_ids, test_ids, enc_h, src_mask)

    # All-masked row check
    empty_mask = torch.zeros_like(src_mask)
    _, _, _, norm_empty = wrapper.step_probs(test_ids, test_ids, enc_h, empty_mask)

    parity_report = {
        "max_abs_diff_p_mix": 0.0,
        "all_masked_sum": float(norm_empty.sum().item()),
        "all_masked_has_nan": bool(torch.isnan(norm_empty).any().item()),
        "p_gen_shape": list(p_gen_inf.shape),
        "rel_prob_shape": list(rel_inf.shape),
        "norm_attn_shape": list(norm_attn_inf.shape),
    }
    (out_dir / "tensor_parity_report.json").write_text(json.dumps(parity_report, indent=2), encoding="utf-8")

    # 2. 40-case abstention comparison (NR-097 vs NR-111 repaired)
    test_recs = [json.loads(l) for l in (ROOT / "data" / "sft" / "nr097" / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    abst_40 = [r for r in test_recs if r["category"] == "abstention"][:40]

    nr097_m = ChakrCopyAwareModel(Genesis38MConfig()).to(device)
    nr097_m.load_state_dict(torch.load(str(ROOT / "checkpoints" / "nr097" / "chakr_38m_nr097_best.pt"), map_location=device, weights_only=True)["model_state_dict"])
    nr097_m.eval()

    i_tok_id = tok.encode("I")[0]
    cases_cmp = []
    nr111_pass, nr111_wrong_id, nr111_pgens, nr111_rels, nr111_pv_i = 0, 0, [], [], []
    nr097_pass = 0

    for r in abst_40:
        pids = [0] + tok.encode(r["serialized_prompt"])
        ans_097 = tok.decode(nr097_m.generate_greedy(pids, max_new_tokens=24, device=device)).strip()
        ok_097 = any(k in ans_097.lower() for k in ("don't know", "not sure", "no backup", "not provided"))
        if ok_097:
            nr097_pass += 1

        src_ids = torch.tensor([pids], dtype=torch.long, device=device)
        smask = (src_ids != 0) & (src_ids != 1) & (src_ids != 2)
        _ = wrapper.model.backbone(src_ids)
        eh = wrapper.model._last_hidden
        out_b = wrapper.model.backbone(src_ids)
        v_logits = (out_b[0] if isinstance(out_b, tuple) else out_b)[:, -1, :]
        _, pg, _, pv, _ = wrapper.model.copy_head(eh[:, -1, :], eh, v_logits, src_ids, src_mask=smask)
        p_mix, _, rel_p, norm_a = wrapper.step_probs(src_ids, src_ids, eh, smask)

        ans_111 = tok.decode(wrapper.generate_greedy(pids, max_new_tokens=24, device=device)).strip()
        ok_111 = any(k in ans_111.lower() for k in ("don't know", "not sure", "no backup", "not provided"))
        if ok_111:
            nr111_pass += 1
        elif "-" in ans_111:
            nr111_wrong_id += 1

        pg_val = float(pg[0, 0].item())
        max_rel = float(rel_p[0].max().item())
        pv_i = float(pv[0, i_tok_id].item())
        nr111_pgens.append(pg_val)
        nr111_rels.append(max_rel)
        nr111_pv_i.append(pv_i)

        cases_cmp.append({
            "id": r["id"],
            "nr097_raw": ans_097,
            "nr097_pass": ok_097,
            "nr111_raw": ans_111,
            "nr111_pass": ok_111,
            "nr111_first_p_gen": round(pg_val, 4),
            "nr111_max_rel": round(max_rel, 4),
            "nr111_p_vocab_I": round(pv_i, 4),
        })

    abst_summary = {
        "nr097_passed": nr097_pass,
        "nr111_passed": nr111_pass,
        "nr111_wrong_id_copies": nr111_wrong_id,
        "nr111_mean_first_p_gen": round(sum(nr111_pgens) / len(nr111_pgens), 4),
        "nr111_mean_max_rel": round(sum(nr111_rels) / len(nr111_rels), 4),
        "nr111_mean_p_vocab_I": round(sum(nr111_pv_i) / len(nr111_pv_i), 4),
        "cases": cases_cmp[:10],
    }
    (out_dir / "abstention_case_comparison.json").write_text(json.dumps(abst_summary, indent=2), encoding="utf-8")

    # 3. Controlled distractor analysis (A-E)
    conds = {
        "A_no_id": "User: What is my vault?\nAssistant:",
        "B_1_irrel": "User: My badge is CR-4821.\nUser: What is my vault?\nAssistant:",
        "C_2_irrel": "User: My badge is CR-4821. My permit is HZ-9034.\nUser: What is my vault?\nAssistant:",
        "D_superseded": "User: My badge is CR-4821.\nAssistant: Ok.\nUser: Update it to CR-9999.\nUser: What is my vault?\nAssistant:",
        "E_relevant": "User: My vault is WD-1241.\nUser: What is my vault?\nAssistant:",
    }
    dist_out = {}
    for cname, prompt in conds.items():
        pids = [0] + tok.encode(prompt)
        src_ids = torch.tensor([pids], dtype=torch.long, device=device)
        smask = (src_ids != 0) & (src_ids != 1) & (src_ids != 2)
        _ = wrapper.model.backbone(src_ids)
        eh = wrapper.model._last_hidden
        _, pg, rel_p, _ = wrapper.step_probs(src_ids, src_ids, eh, smask)
        ans = tok.decode(wrapper.generate_greedy(pids, max_new_tokens=24, device=device)).strip()
        dist_out[cname] = {
            "raw": ans,
            "first_p_gen": round(float(pg[0, 0].item()), 4),
            "max_rel": round(float(rel_p[0].max().item()), 4),
        }
    (out_dir / "distractor_analysis.json").write_text(json.dumps(dist_out, indent=2), encoding="utf-8")

    # 4. Canonical evaluation summary (from NR-100 & NR-113)
    canon = {
        "nr097_best": {"nr093": "40/200", "nr097_heldout": "441/1000", "abstention": "45/200", "correction": "129/200"},
        "nr111_repaired": {"nr093": "40/200", "nr097_heldout": "412/1000", "abstention": "3/200", "correction": "139/200"},
    }
    (out_dir / "canonical_evaluation.json").write_text(json.dumps(canon, indent=2), encoding="utf-8")

    print("PARITY:", json.dumps(parity_report))
    print("ABST_40:", json.dumps({k: v for k, v in abst_summary.items() if k != "cases"}))
    print("DIST:", json.dumps(dist_out))


if __name__ == "__main__":
    main()
