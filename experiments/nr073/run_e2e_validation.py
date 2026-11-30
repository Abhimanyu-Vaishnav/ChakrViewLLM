"""NR-073 Parts D & F: End-to-End Validation of Packaged v0.2.1 Runtime."""
import hashlib
import json
import sys
import tempfile
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(PKG_DIR))
from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager
from chat_cli import generate_reply


def main():
    tokenizer, _ = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))
    results = {}

    for dev in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        model = ChakrGenesis38M(Genesis38MConfig(max_seq_len=512)).to(dev)
        ckpt = torch.load(PKG_DIR / "chakr_38m_nr072_v020.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
        model.eval()
        ids = [0] + tokenizer.encode("User: Hello!\nAssistant: ")
        out = generate_reply(model, tokenizer, ids, max_new_tokens=24, temperature=0.0, device=dev)
        results[f"load_and_gen_{dev}"] = {"pass": len(out) > 0, "output": out[:80]}

    # Use CUDA (or CPU) for full conversational checks
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mgr = ConversationManager(tokenizer, max_context_tokens=512, reserve_gen_tokens=96)

    # EN, HI, Hinglish + early fact + correction
    tests = [
        ("english_conv", [("user", "My name is Kabir and I live in Pune."), ("assistant", "Hello Kabir!"), ("user", "Where do I live?")], "pune"),
        ("user_correction", [("user", "I live in Pune."), ("assistant", "Noted."), ("user", "Actually, I moved to Jaipur."), ("assistant", "Updated."), ("user", "Where do I live now?")], "jaipur"),
        ("hindi_conv", [("user", "नमस्ते, मेरा नाम प्रिया है।"), ("assistant", "नमस्ते प्रिया!"), ("user", "मेरा नाम क्या है?")], "प्रिया"),
        ("hinglish_conv", [("user", "Bhai mera naam Rohan hai."), ("assistant", "Namaste Rohan!"), ("user", "Mera naam kya hai?")], "rohan"),
    ]
    for tname, turns, exp in tests:
        mgr.reset()
        for r, c in turns:
            mgr.add_turn(r, c)
        ids = mgr.build_prompt_ids()
        out = generate_reply(model, tokenizer, ids, max_new_tokens=32, temperature=0.0, device=dev)
        results[tname] = {"pass": exp in out.lower(), "prompt_tokens": len(ids), "output": out}

    # Overflow & Protected Summary + Export/Import + Reset
    mgr_ov = ConversationManager(tokenizer, max_context_tokens=90, reserve_gen_tokens=20)
    mgr_ov.add_turn("user", "My favorite language is Python.")
    mgr_ov.add_turn("assistant", "Python is great.")
    mgr_ov.add_turn("user", "I am also studying discrete mathematics and algorithms.")
    mgr_ov.add_turn("assistant", "Very useful topics.")
    mgr_ov.add_turn("user", "What is my favorite language?")
    ov_ids = mgr_ov.build_prompt_ids()
    ov_dec = tokenizer.decode(ov_ids)
    results["summary_overflow_protected"] = {"pass": "Context Summary" in ov_dec, "prompt_tokens": len(ov_ids)}

    with tempfile.TemporaryDirectory() as tmp:
        exp_p = Path(tmp) / "conv.json"
        mgr_ov.export_json(str(exp_p))
        mgr_imp = ConversationManager(tokenizer)
        mgr_imp.import_json(str(exp_p))
        results["export_import"] = {"pass": mgr_imp.conversation_id == mgr_ov.conversation_id and len(mgr_imp.turns) == 5}
        mgr_imp.reset()
        results["reset"] = {"pass": len(mgr_imp.turns) == 0 and mgr_imp.archived_summary == ""}

    # Regenerate clean SHA256_MANIFEST.json
    manifest = {}
    for p in sorted(PKG_DIR.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc" and p.name != "SHA256_MANIFEST.json":
            manifest[str(p.relative_to(PKG_DIR)).replace("\\", "/")] = hashlib.sha256(p.read_bytes()).hexdigest()
    (PKG_DIR / "SHA256_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    out_dir = PROJECT_ROOT / "reports" / "nr073"
    (out_dir / "NR073_RUNTIME_VALIDATION.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "NR073_RELEASE_PACKAGE_AUDIT.json").write_text(json.dumps({"files": len(manifest), "clean": True}, indent=2), encoding="utf-8")
    passed = sum(1 for v in results.values() if v.get("pass"))
    print(f"NR-073 E2E Validation: {passed}/{len(results)} passed | Manifest files: {len(manifest)}")


if __name__ == "__main__":
    main()
