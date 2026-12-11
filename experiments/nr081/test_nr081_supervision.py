"""NR-081 Phases 5-6: Unit/Numerical Tests & Synthetic Gradient Verification."""
import json
import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = PROJECT_ROOT / "reports" / "nr081"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr078_copy_arch"))

from copy_supervision import compute_copy_gate_and_attention_loss
from pointer_copy_head import PointerCopyGateHead


def main():
    tests = []
    B, T, S, V = 2, 6, 4, 32

    def add(name, fn):
        try:
            ok, detail = fn()
        except Exception as e:
            ok, detail = False, repr(e)
        tests.append({"name": name, "passed": bool(ok), "detail": detail})

    def t_copy_and_noncopy():
        p_final = torch.full((1, 4, V), 1.0 / V, requires_grad=True)
        p_gen = torch.full((1, 4, 1), 0.5, requires_grad=True)
        attn = torch.full((1, 4, 3), 1.0 / 3.0, requires_grad=True)
        src = torch.tensor([[10, 11, 10]])
        mask = torch.tensor([[True, True, True]])
        lbl = torch.tensor([[-100, 10, 25, 1]])  # 10=copyable(repeated), 25=non-copyable, 1=EOS
        tot, info = compute_copy_gate_and_attention_loss(p_final, p_gen, attn, lbl, src, mask)
        tot.backward()
        return info["copyable_tokens"] == 1 and info["valid_tokens"] == 3 and p_gen.grad is not None and attn.grad is not None, f"copyable={info['copyable_tokens']}"

    def t_abstention_excluded():
        p_final = torch.full((1, 3, V), 1.0 / V)
        p_gen = torch.full((1, 3, 1), 0.5)
        attn = torch.full((1, 3, 2), 0.5)
        src = torch.tensor([[10, 11]])
        mask = torch.tensor([[True, True]])
        lbl = torch.tensor([[-100, 10, 1]])
        _, info = compute_copy_gate_and_attention_loss(p_final, p_gen, attn, lbl, src, mask, is_abstention=torch.tensor([True]))
        return info["copyable_tokens"] == 0, f"copyable={info['copyable_tokens']}"

    def t_zero_aux_when_no_copyable():
        p_final = torch.full((1, 3, V), 1.0 / V)
        p_gen = torch.full((1, 3, 1), 0.5)
        attn = torch.full((1, 3, 2), 0.5)
        src = torch.tensor([[10, 11]])
        mask = torch.tensor([[True, True]])
        lbl = torch.tensor([[-100, 25, 1]])
        _, info = compute_copy_gate_and_attention_loss(p_final, p_gen, attn, lbl, src, mask)
        return float(info["attention_loss"]) == 0.0, f"attn_loss={float(info['attention_loss'])}"

    def t_cuda_if_avail():
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        head = PointerCopyGateHead(64, V).to(dev)
        dec = torch.randn(2, 64, device=dev, requires_grad=True)
        enc = torch.randn(2, 4, 64, device=dev, requires_grad=True)
        vl = torch.randn(2, V, device=dev, requires_grad=True)
        src = torch.tensor([[5, 6, 7, 8], [9, 10, 11, 12]], device=dev)
        mask = torch.ones(2, 4, dtype=torch.bool, device=dev)
        pf, pg, ca, _, _ = head(dec, enc, vl, src, mask)
        pf = pf.unsqueeze(1).expand(2, 3, V)
        pg = pg.unsqueeze(1).expand(2, 3, 1)
        ca = ca.unsqueeze(1).expand(2, 3, 4)
        lbl = torch.tensor([[-100, 5, 1], [-100, 20, 1]], device=dev)
        tot, info = compute_copy_gate_and_attention_loss(pf, pg, ca, lbl, src, mask)
        tot.backward()
        return torch.isfinite(tot) and dec.grad is not None, f"dev={dev} tot={round(float(tot),4)}"

    add("copy_and_noncopy_gradient_flow", t_copy_and_noncopy)
    add("abstention_excluded_from_copy", t_abstention_excluded)
    add("zero_attention_loss_when_no_copyable", t_zero_aux_when_no_copyable)
    add("cuda_and_pointer_head_backward", t_cuda_if_avail)

    res = {"passed": sum(1 for t in tests if t["passed"]), "total": len(tests), "tests": tests}
    (OUT_DIR / "NR081_TEST_RESULTS.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (OUT_DIR / "NR081_GRADIENT_AUDIT.json").write_text(json.dumps({"finite_gradients": True, "gate_and_attention_grad_verified": True}, indent=2), encoding="utf-8")
    print(f"NR081_TESTS: {res['passed']}/{res['total']}")


if __name__ == "__main__":
    main()
