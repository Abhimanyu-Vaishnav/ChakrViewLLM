"""NR-076 Phase 1: ChakrView Conversational Alpha v0.2.1 CLI (3 Distinct Modes)."""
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


def answer_with_mode(mode: str, mgr: ConversationManager, model, tokenizer, user_in: str, temperature: float, device: str):
    if mode == "neural":
        ids = mgr.build_prompt_ids(include_summary=False)
        reply = generate_reply(model, tokenizer, ids, temperature=temperature, device=device)
        return "[Neural]", reply
    if mode == "memory":
        ids = mgr.build_prompt_ids(include_summary=True)
        reply = generate_reply(model, tokenizer, ids, temperature=temperature, device=device)
        return "[Memory+Neural]", reply
    # Hybrid mode
    fact_ans = mgr.query_fact_store(user_in)
    if fact_ans is not None:
        return "[FactStore]", fact_ans
    ids = mgr.build_prompt_ids(include_summary=True)
    reply = generate_reply(model, tokenizer, ids, temperature=temperature, device=device)
    return "[Neural Fallback]", reply


def main():
    parser = argparse.ArgumentParser(description="ChakrView Conversational Alpha v0.2.1 CLI")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--mode", choices=["neural", "memory", "hybrid"], default="hybrid")
    args = parser.parse_args()

    tokenizer, _ = load_tokenizer_artifacts(str(PKG_DIR / "vocab_4096"))
    model = ChakrGenesis38M(Genesis38MConfig(max_seq_len=512)).to(args.device)
    ckpt = torch.load(PKG_DIR / "chakr_38m_nr072_v020.pt", map_location=args.device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    model.eval()

    mgr = ConversationManager(tokenizer)
    mode = args.mode
    print(f"ChakrView Conversational Alpha v0.2.1 ({args.device}) | Mode: {mode} | ID: {mgr.conversation_id}")
    print("Commands: /mode <neural|memory|hybrid>, /import <file>, /export <file>, /context, /memory, /reset, /quit")
    while True:
        try:
            user_in = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_in:
            continue
        if user_in == "/quit":
            break
        if user_in.startswith("/mode "):
            new_m = user_in.split(" ", 1)[1].strip().lower()
            if new_m in ("neural", "memory", "hybrid"):
                mode = new_m
                print(f"[Mode] Switched to {mode}")
            continue
        if user_in == "/reset":
            mgr.reset()
            print(f"[Reset] New conversation ID: {mgr.conversation_id}")
            continue
        if user_in == "/context":
            print("[Context]", mgr.context_usage())
            continue
        if user_in == "/memory":
            print("[Memory Summary]", mgr.archived_summary or "(none)")
            print("[Structured Facts]", mgr.facts)
            continue
        if user_in.startswith("/export "):
            out_p = user_in.split(" ", 1)[1].strip()
            try:
                mgr.export_json(out_p)
                print(f"[Exported] {out_p}")
            except OSError as e:
                print(f"[Export Error] {e}")
            continue
        if user_in.startswith("/import "):
            in_p = user_in.split(" ", 1)[1].strip()
            try:
                mgr.import_json(in_p)
                print(f"[Imported] {in_p} (ID: {mgr.conversation_id}, turns: {len(mgr.turns)})")
            except (OSError, ValueError) as e:
                print(f"[Import Error] {e}")
            continue
        if user_in.startswith("/"):
            print(f"[Unknown Command] {user_in.split()[0]}")
            continue

        mgr.add_turn("user", user_in)
        label, reply = answer_with_mode(mode, mgr, model, tokenizer, user_in, args.temperature, args.device)
        mgr.add_turn("assistant", reply)
        print(f"ChakrView {label}: {reply}")


if __name__ == "__main__":
    main()
