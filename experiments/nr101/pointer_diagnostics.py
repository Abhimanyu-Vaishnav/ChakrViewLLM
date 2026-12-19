"""NR-101 Pointer-Attention Diagnostic Harness (Inference-Only, No Weight Modifications)."""
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "nr079"))

from nr079_model import ChakrCopyAwareModel


@torch.inference_mode()
def trace_generation(
    model: ChakrCopyAwareModel,
    tok: Any,
    prompt_ids: List[int],
    expected_text: Optional[str],
    device: str,
    max_new_tokens: int = 24,
    src_mask_override: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Run greedy generation step-by-step and capture pointer attention, p_gen, and hit rates."""
    src_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    if src_mask_override is not None:
        src_mask = src_mask_override.to(device)
    else:
        src_mask = (src_ids != 0) & (src_ids != 1) & (src_ids != 2)

    # Encode source once
    _ = model.backbone(src_ids)
    enc_hidden = model._last_hidden  # [1, S, H]

    exp_ids = tok.encode(expected_text) if expected_text else []
    exp_positions = []
    if exp_ids:
        first_id = exp_ids[0]
        exp_positions = [i for i, tid in enumerate(prompt_ids) if tid == first_id]

    cur_ids = src_ids.clone()
    generated_ids = []
    steps = []
    first_tok_ptr_hit = False

    for step_idx in range(max_new_tokens):
        out = model.backbone(cur_ids)
        logits = out[0] if isinstance(out, tuple) else out
        dec_hidden = model._last_hidden[:, -1, :]  # [1, H]
        vocab_logits = logits[:, -1, :]            # [1, V]

        p_final, p_gen, copy_attn, p_vocab, p_copy = model.copy_head(
            dec_hidden, enc_hidden, vocab_logits, src_ids, src_mask=src_mask
        )

        next_id = int(torch.argmax(p_final, dim=-1).item())
        top_pos = int(torch.argmax(copy_attn[0], dim=-1).item())
        top_attn_prob = float(copy_attn[0, top_pos].item())
        p_gen_val = float(p_gen[0, 0].item())

        if step_idx == 0 and exp_positions:
            first_tok_ptr_hit = top_pos in exp_positions

        steps.append({
            "step": step_idx,
            "next_id": next_id,
            "next_tok": tok.decode([next_id]),
            "p_gen": round(p_gen_val, 4),
            "top_pos": top_pos,
            "top_attn_prob": round(top_attn_prob, 4),
            "top_src_id": int(prompt_ids[top_pos]) if top_pos < len(prompt_ids) else None,
            "top_src_tok": tok.decode([int(prompt_ids[top_pos])]) if top_pos < len(prompt_ids) else "",
        })

        if next_id == 2:
            break
        generated_ids.append(next_id)
        cur_ids = torch.cat([cur_ids, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)

    raw_resp = tok.decode(generated_ids).strip()
    exact_ok = bool(expected_text and expected_text.lower() in raw_resp.lower())
    mean_p_gen = round(sum(s["p_gen"] for s in steps) / len(steps), 4) if steps else None

    return {
        "raw_response": raw_resp,
        "exact_match": exact_ok,
        "first_tok_ptr_hit": first_tok_ptr_hit,
        "exp_first_positions": exp_positions,
        "mean_p_gen": mean_p_gen,
        "first_step_p_gen": steps[0]["p_gen"] if steps else None,
        "steps": steps[:6],
    }
