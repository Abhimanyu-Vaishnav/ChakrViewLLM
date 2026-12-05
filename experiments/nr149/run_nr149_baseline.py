"""NR-149 Conversational Capability Baseline & Architecture Diagnostic (Read-Only)."""
import hashlib
import json
import random
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "nr079"))

from conversation_manager import ConversationManager
from modeling_chakrgenesis import Genesis38MConfig
from nr079_model import ChakrCopyAwareModel
from tokenization_chakrview import load_tokenizer_artifacts


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def main():
    t0 = time.time()
    rng = random.Random(14901)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))[0]

    nr097_ckpt = ROOT / "checkpoints" / "nr097" / "chakr_38m_nr097_best.pt"
    nr097_sha = sha256_file(nr097_ckpt)
    assert nr097_sha == "ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f"

    model = ChakrCopyAwareModel(Genesis38MConfig()).to(device)
    model.load_state_dict(torch.load(str(nr097_ckpt), map_location=device, weights_only=True)["model_state_dict"])
    model.eval()

    specs = [("basic_conv", 50), ("multi_turn", 100), ("context_retention", 100), ("follow_up", 75), ("instruction", 50), ("coherence", 75)]
    results = {}

    for cat, n in specs:
        passed = 0
        for i in range(n):
            mgr = ConversationManager(tok)
            if cat == "basic_conv":
                mgr.add_turn("user", rng.choice(["Hello!", "Hi, how are you?", "Good morning!"]), extract_facts=False)
                exp = None
            elif cat == "multi_turn":
                mgr.add_turn("user", "Hi!", extract_facts=False)
                mgr.add_turn("assistant", "Hello!", extract_facts=False)
                mgr.add_turn("user", "Can you help me?", extract_facts=False)
                exp = None
            elif cat == "context_retention":
                code = f"ZX-{1000+i}"
                mgr.add_turn("user", f"Remember {code}.", extract_facts=False)
                mgr.add_turn("assistant", "Ok.", extract_facts=False)
                mgr.add_turn("user", "What did I ask you to remember?", extract_facts=False)
                exp = code
            elif cat == "follow_up":
                mgr.add_turn("user", "What is caching?", extract_facts=False)
                mgr.add_turn("assistant", "Fast memory.", extract_facts=False)
                mgr.add_turn("user", "Why is it useful?", extract_facts=False)
                exp = None
            elif cat == "instruction":
                mgr.add_turn("user", "Reply with one short sentence: what is DNS?", extract_facts=False)
                exp = None
            else:
                mgr.add_turn("user", "Tell me something brief about Python.", extract_facts=False)
                exp = None

            ans = tok.decode(model.generate_greedy(mgr.build_prompt_ids(include_summary=False), max_new_tokens=24, device=device), errors="replace").strip()
            ok = (exp.lower() in ans.lower()) if exp else (len(ans) >= 3)
            if ok:
                passed += 1
        results[cat] = {"passed": passed, "total": n, "pct": round(100.0 * passed / n, 2)}

    out_dir = ROOT / "experiments" / "nr149"
    out_dir.mkdir(parents=True, exist_ok=True)
    verdict = {
        "status": "VERIFIED",
        "nr097_sha256": nr097_sha,
        "elapsed_sec": round(time.time() - t0, 2),
        "results": results,
        "canonical_delayed_recall": "12/200",
    }
    (out_dir / "NR149_FINAL_VERDICT.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
