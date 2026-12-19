"""NR-064 Phase 2: 38M Architecture, Tied-Embedding & Checkpoint Integrity Audit."""
import json
import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "artifacts" / "huggingface" / "chakrview-conversational-alpha"))
from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M


def main():
    cfg = Genesis38MConfig()
    m = ChakrGenesis38M(cfg)
    named = dict(m.named_parameters())
    emb_key = [k for k in named if "emb" in k.lower()][0]
    head_key = [k for k in named if "head" in k.lower() or "out" in k.lower() or "lm_head" in k.lower()]
    # Check state_dict keys (state_dict includes tied keys)
    sd = m.state_dict()
    sd_ptrs = {}
    for k, v in sd.items():
        sd_ptrs.setdefault(v.data_ptr(), []).append(k)
    tied_groups = [keys for keys in sd_ptrs.values() if len(keys) > 1]
    print("Embedding key:", emb_key)
    print("Tied parameter groups in state_dict:", tied_groups)
    print("Unique trainable parameters:", sum(p.numel() for p in m.parameters()))

    ckpts = {
        "stage1_38m": PROJECT_ROOT / "experiments" / "stage1_nr058b" / "chakr_chakrgenesis38m_stage1_final.pt",
        "conversational_sft": PROJECT_ROOT / "experiments" / "cv24h_release" / "chakr_38m_conversational_sft.pt",
    }
    results = {"tied_groups": tied_groups, "unique_params": sum(p.numel() for p in m.parameters()), "checkpoints": {}}

    for cname, cpath in ckpts.items():
        for dev_name in ["cpu", "cuda"]:
            if dev_name == "cuda" and not torch.cuda.is_available():
                continue
            dev = torch.device(dev_name)
            model = ChakrGenesis38M(cfg).to(dev)
            raw = torch.load(cpath, map_location=dev, weights_only=False)
            state = raw.get("model_state_dict", raw)
            model.load_state_dict(state, strict=True)
            model.eval()
            x = torch.tensor([[0, 10, 20, 30]], dtype=torch.long, device=dev)
            with torch.no_grad():
                logits = model(x)[0]
            finite = bool(torch.isfinite(logits).all().item())
            # Verify tied storage after load
            msd = model.state_dict()
            ptrs = {}
            for k, v in msd.items():
                ptrs.setdefault(v.data_ptr(), []).append(k)
            tied_after = [ks for ks in ptrs.values() if len(ks) > 1]
            results["checkpoints"][f"{cname}_{dev_name}"] = {
                "shape": list(logits.shape),
                "finite_logits": finite,
                "tied_after_load": tied_after,
            }
            print(f"{cname} ({dev_name}): shape={list(logits.shape)}, finite={finite}, tied={tied_after}")

    (PROJECT_ROOT / "reports" / "nr064" / "arch_audit_38m.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
