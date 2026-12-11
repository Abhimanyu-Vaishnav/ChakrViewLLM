"""NR-065 Phase 6: True Two-Process Fresh-Restart Checkpoint Resume Test (CPU)."""
import json
import random
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DIAG_DIR = PROJECT_ROOT / "experiments" / "nr065" / "diagnostic_runs"
DIAG_DIR.mkdir(parents=True, exist_ok=True)

WORKER_CODE = """
import json, random, sys, torch
import torch.nn as nn
from pathlib import Path

PROJECT_ROOT = Path(r"__ROOT__")
sys.path.insert(0, str(PROJECT_ROOT / "artifacts" / "huggingface" / "chakrview-conversational-alpha"))
from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M

mode = sys.argv[1]
diag_dir = PROJECT_ROOT / "experiments" / "nr065" / "diagnostic_runs"
cfg = Genesis38MConfig()
torch.manual_seed(42)
random.seed(42)

# Deterministic synthetic diagnostic batch stream
batches = [torch.randint(0, cfg.vocab_size, (2, 32)) for _ in range(10)]

def step_fn(model, opt, x):
    logits = model(x)[0]
    loss = nn.functional.cross_entropy(logits[:, :-1, :].contiguous().view(-1, cfg.vocab_size), x[:, 1:].contiguous().view(-1))
    loss.backward()
    opt.step()
    opt.zero_grad()
    return float(loss.item())

model = ChakrGenesis38M(cfg)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

if mode == "ref":
    losses = [step_fn(model, opt, batches[i]) for i in range(10)]
    torch.save({"losses": losses, "w0": model.embedding.weight.detach().clone()}, diag_dir / "ref_10.pt")
elif mode == "proc_a":
    losses = [step_fn(model, opt, batches[i]) for i in range(5)]
    torch.save({
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "step": 5,
        "py_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "losses": losses,
    }, diag_dir / "resume_step5.pt")
elif mode == "proc_b":
    ckpt = torch.load(diag_dir / "resume_step5.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    opt.load_state_dict(ckpt["opt"])
    random.setstate(ckpt["py_rng"])
    torch.set_rng_state(ckpt["torch_rng"])
    losses = ckpt["losses"] + [step_fn(model, opt, batches[i]) for i in range(5, 10)]
    torch.save({"losses": losses, "w0": model.embedding.weight.detach().clone()}, diag_dir / "resumed_10.pt")
""".replace("__ROOT__", str(PROJECT_ROOT))


def main():
    worker_path = DIAG_DIR / "_resume_worker.py"
    worker_path.write_text(WORKER_CODE, encoding="utf-8")
    py = sys.executable

    subprocess.run([py, str(worker_path), "ref"], check=True)
    subprocess.run([py, str(worker_path), "proc_a"], check=True)
    subprocess.run([py, str(worker_path), "proc_b"], check=True)

    import torch
    ref = torch.load(DIAG_DIR / "ref_10.pt", weights_only=False)
    res = torch.load(DIAG_DIR / "resumed_10.pt", weights_only=False)
    max_loss_diff = max(abs(a - b) for a, b in zip(ref["losses"], res["losses"]))
    max_w_diff = float((ref["w0"] - res["w0"]).abs().max().item())

    out = {
        "mission": "NR-065",
        "max_loss_diff": max_loss_diff,
        "max_weight_diff": max_w_diff,
        "exact_match": (max_loss_diff < 1e-6 and max_w_diff < 1e-6),
    }
    (PROJECT_ROOT / "reports" / "nr065" / "NR065_CHECKPOINT_RECOVERY_AUDIT.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(f"Fresh-Process Resume Test: max_loss_diff={max_loss_diff:.2e}, max_w_diff={max_w_diff:.2e}, exact_match={out['exact_match']}")


if __name__ == "__main__":
    main()
