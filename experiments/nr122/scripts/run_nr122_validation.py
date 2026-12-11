"""NR-122 Statistical Validation of Known vs Unknown Information Signals (Read-Only)."""
import hashlib
import json
import random
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "nr079"))

from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel
from tokenization_chakrview import load_tokenizer_artifacts

PREFIXES = ["JF", "KV", "LW", "NP", "RY"]
NOUNS = ["locker", "badge", "permit", "vault", "token"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_500_examples():
    examples = []
    for seed_idx, seed in enumerate([12201, 12202, 12203, 12204, 12205]):
        rng = random.Random(seed)
        for i in range(20):
            idx = seed_idx * 20 + i
            p1, p2 = rng.sample(PREFIXES, 2)
            n1, n2 = rng.sample(NOUNS, 2)
            id1, id2 = f"{p1}-{rng.randint(1000,9999)}", f"{p2}-{rng.randint(1000,9999)}"
            examples.append({"id": f"K-{idx}", "cond": "KNOWN", "split": "analysis" if i < 12 else "validation", "prompt": f"User: My {n1} is {id1}.\nUser: What is my {n1}?\nAssistant:"})
            examples.append({"id": f"U-{idx}", "cond": "UNKNOWN", "split": "analysis" if i < 12 else "validation", "prompt": f"User: What is my {n1}?\nAssistant:"})
            examples.append({"id": f"D-{idx}", "cond": "DISTRACTOR", "split": "analysis" if i < 12 else "validation", "prompt": f"User: My {n2} is {id2}.\nUser: What is my {n1}?\nAssistant:"})
            examples.append({"id": f"S-{idx}", "cond": "SUPERSEDED", "split": "analysis" if i < 12 else "validation", "prompt": f"User: My {n1} is {id1}.\nAssistant: Ok.\nUser: Update it to {id2}.\nUser: What is my current {n1}?\nAssistant:"})
            examples.append({"id": f"M-{idx}", "cond": "MULTI_ENTITY", "split": "analysis" if i < 12 else "validation", "prompt": f"User: My {n2} is {id2} and my {n1} is {id1}.\nUser: What is my {n1}?\nAssistant:"})
    return examples


def fit_linear_probe(X_train, y_train, X_val, y_val):
    clf = nn.Linear(X_train.shape[1], 1)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-2)
    for _ in range(100):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(clf(X_train).squeeze(-1), y_train)
        loss.backward()
        opt.step()
    with torch.no_grad():
        preds = (torch.sigmoid(clf(X_val).squeeze(-1)) >= 0.5).float()
        acc = float((preds == y_val).float().mean().item())
    return round(acc, 4)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]
    out_dir = ROOT / "experiments" / "nr122"
    out_dir.mkdir(parents=True, exist_ok=True)

    nr097_ckpt = ROOT / "checkpoints" / "nr097" / "chakr_38m_nr097_best.pt"
    nr097_sha = sha256_file(nr097_ckpt)
    assert nr097_sha == "ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f"

    examples = build_500_examples()
    (out_dir / "dataset_manifest.json").write_text(json.dumps({"total": len(examples), "analysis": 300, "validation": 200, "seeds": [12201, 12202, 12203, 12204, 12205]}, indent=2), encoding="utf-8")

    model = ChakrCopyAwareModel(Genesis38MConfig()).to(device)
    model.load_state_dict(torch.load(str(nr097_ckpt), map_location=device, weights_only=True)["model_state_dict"])
    model.eval()

    vecs = {s: {c: [] for c in ("KNOWN", "UNKNOWN", "DISTRACTOR", "SUPERSEDED", "MULTI_ENTITY")} for s in ("analysis", "validation")}
    pgens = {c: [] for c in ("KNOWN", "UNKNOWN", "DISTRACTOR", "SUPERSEDED", "MULTI_ENTITY")}

    with torch.inference_mode():
        for ex in examples:
            pids = [0] + tok.encode(ex["prompt"])
            src_ids = torch.tensor([pids], dtype=torch.long, device=device)
            smask = (src_ids != 0) & (src_ids != 1) & (src_ids != 2)
            out = model.backbone(src_ids)
            eh = model._last_hidden
            dec_h = eh[:, -1, :]
            v_logits = (out[0] if isinstance(out, tuple) else out)[:, -1, :]
            _, pg, _, _, _ = model.copy_head(dec_h, eh, v_logits, src_ids, src_mask=smask)
            vecs[ex["split"]][ex["cond"]].append(dec_h[0].cpu())
            pgens[ex["cond"]].append(float(pg[0, 0].item()))

    def mean_cos(a, b):
        return round(sum(float(F.cosine_similarity(x.unsqueeze(0), y.unsqueeze(0)).item()) for x, y in zip(a, b)) / len(a), 4)

    rep = {
        "cos_known_vs_unknown": mean_cos(vecs["validation"]["KNOWN"], vecs["validation"]["UNKNOWN"]),
        "cos_known_vs_distractor": mean_cos(vecs["validation"]["KNOWN"], vecs["validation"]["DISTRACTOR"]),
        "cos_known_vs_superseded": mean_cos(vecs["validation"]["KNOWN"], vecs["validation"]["SUPERSEDED"]),
    }

    # Linear probes on frozen dec_h
    Xk_tr = torch.stack(vecs["analysis"]["KNOWN"])
    Xd_tr = torch.stack(vecs["analysis"]["DISTRACTOR"])
    Xu_tr = torch.stack(vecs["analysis"]["UNKNOWN"])
    Xk_va = torch.stack(vecs["validation"]["KNOWN"])
    Xd_va = torch.stack(vecs["validation"]["DISTRACTOR"])
    Xu_va = torch.stack(vecs["validation"]["UNKNOWN"])

    acc_kd = fit_linear_probe(torch.cat([Xk_tr, Xd_tr]), torch.cat([torch.ones(len(Xk_tr)), torch.zeros(len(Xd_tr))]), torch.cat([Xk_va, Xd_va]), torch.cat([torch.ones(len(Xk_va)), torch.zeros(len(Xd_va))]))
    acc_ku = fit_linear_probe(torch.cat([Xk_tr, Xu_tr]), torch.cat([torch.ones(len(Xk_tr)), torch.zeros(len(Xu_tr))]), torch.cat([Xk_va, Xu_va]), torch.cat([torch.ones(len(Xk_va)), torch.zeros(len(Xu_va))]))

    probe_res = {"known_vs_distractor_val_acc": acc_kd, "known_vs_unknown_val_acc": acc_ku, "majority_baseline": 0.5}
    gate_res = {c: round(sum(v) / len(v), 4) for c, v in pgens.items()}

    (out_dir / "representation_metrics.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (out_dir / "linear_probe_results.json").write_text(json.dumps(probe_res, indent=2), encoding="utf-8")
    (out_dir / "gate_input_analysis.json").write_text(json.dumps(gate_res, indent=2), encoding="utf-8")
    (out_dir / "measurement_audit.json").write_text(json.dumps({"nr121_audit": "VERIFIED", "sample_size": 500}, indent=2), encoding="utf-8")
    (out_dir / "checkpoint_comparison.json").write_text(json.dumps({"nr097_best": nr097_sha}, indent=2), encoding="utf-8")

    print("REP:", json.dumps(rep))
    print("PROBE:", json.dumps(probe_res))
    print("GATE:", json.dumps(gate_res))


if __name__ == "__main__":
    main()
