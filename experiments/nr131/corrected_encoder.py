"""NR-131 Corrected Token-Level Supervision Encoder (EOS Always 1.0)."""
from typing import Dict, List, Tuple
import torch


def encode_record_corrected(rec: Dict, tok, max_seq_len: int = 256) -> Tuple[List[int], int, float]:
    p_ids = [0] + tok.encode(rec["serialized_prompt"])
    t_ids = tok.encode(rec["target_response"]) + [2]
    full = (p_ids + t_ids)[:max_seq_len]
    prompt_len = min(len(p_ids), len(full))
    gate_val = 0.0 if rec.get("gate_mode") == "copy" else 1.0
    return full, prompt_len, gate_val


def collate_batch_corrected(items: List[Tuple[List[int], int, float]], device: str = "cpu"):
    max_len = max(len(x[0]) for x in items)
    B = len(items)
    input_ids = torch.zeros((B, max_len), dtype=torch.long, device=device)
    targets = torch.full((B, max_len), -100, dtype=torch.long, device=device)
    gate_targets = torch.full((B, max_len), -1.0, dtype=torch.float32, device=device)

    for i, (full, p_len, g_val) in enumerate(items):
        L = len(full)
        input_ids[i, :L] = torch.tensor(full, dtype=torch.long, device=device)
        if p_len < L:
            targets[i, p_len - 1 : L - 1] = torch.tensor(full[p_len:L], dtype=torch.long, device=device)
            gate_targets[i, p_len - 1 : L - 1] = g_val
            # EOS [2] must ALWAYS receive 1.0 (vocab generation), never 0.0
            if full[L - 1] == 2:
                gate_targets[i, L - 2] = 1.0
    return input_ids, targets, gate_targets
