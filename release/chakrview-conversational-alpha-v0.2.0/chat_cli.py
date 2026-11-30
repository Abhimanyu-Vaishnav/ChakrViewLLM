"""NR-073 Part A & C: ChakrView Conversational Alpha v0.2.1 CLI."""
import argparse
import sys
from pathlib import Path
import torch

PKG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_DIR))
from modeling_chakrgenesis import Genesis38MConfig, ChakrGenesis38M
from tokenization_chakrview import load_tokenizer_artifacts
from conversation_manager import ConversationManager


def generate_reply(model, tokenizer, prompt_ids, max_new_tokens=96, temperature=0.7, top_p=0.9, rep_penalty=1.15, device="cpu"):
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    gen = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(x[:, -512:])[0][0, -1, :]
            for tok in set(gen[-32:]):
                logits[tok] = logits[tok] / rep_penalty
            if temperature <= 0.0:
                nxt = int(torch.argmax(logits).item())
            else:
                probs = torch.softmax(logits / temperature, dim=-1)
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cum = torch.cumsum(sorted_probs, dim=-1)
                mask = cum - sorted_probs > top_p
                sorted_probs[mask] = 0.0
                sorted_probs = sorted_probs / sorted_probs.sum()
                nxt = int(sorted_idx[torch.multinomial(sorted_probs, 1)].item())
            if nxt in (1, 2):
                break
            gen.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], device=device)], dim=1)
    return tokenizer.decode(gen).strip()


def main():
    parser = argparse.ArgumentParser(description="ChakrView Conversational Alpha v0.2.1 CLI")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    tokenizer, _ = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))
    model = ChakrGenesis38M(Genesis38MConfig(max_seq_len=512)).to(args.device)
    ckpt = torch.load(PKG_DIR / "chakr_38m_nr072_v020.pt", map_location=args.device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    model.eval()

    mgr = ConversationManager(tokenizer)
    print(f"ChakrView Conversational Alpha v0.2.1 ({args.device}) | ID: {mgr.conversation_id}")
    print("Commands: /import <file>, /export <file>, /context, /memory, /reset, /quit")
    while True:
        try:
            user_in = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_in:
            continue
        if user_in == "/quit":
            break
        if user_in == "/reset":
            mgr.reset()
            print(f"[Reset] New conversation ID: {mgr.conversation_id}")
            continue
        if user_in == "/context":
            print("[Context]", mgr.context_usage())
            continue
        if user_in == "/memory":
            print("[Memory Summary]", mgr.archived_summary or "(none)")
            continue
        if user_in.startswith("/export "):
            out_p = user_in.split(" ", 1)[1].strip()
            mgr.export_json(out_p)
            print(f"[Exported] {out_p}")
            continue
        if user_in.startswith("/import "):
            in_p = user_in.split(" ", 1)[1].strip()
            mgr.import_json(in_p)
            print(f"[Imported] {in_p} (ID: {mgr.conversation_id}, turns: {len(mgr.turns)})")
            continue

        mgr.add_turn("user", user_in)
        ids = mgr.build_prompt_ids()
        reply = generate_reply(model, tokenizer, ids, temperature=args.temperature, device=args.device)
        mgr.add_turn("assistant", reply)
        print(f"ChakrView: {reply}")


if __name__ == "__main__":
    main()
