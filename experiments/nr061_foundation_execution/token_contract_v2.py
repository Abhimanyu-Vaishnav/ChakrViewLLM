"""NR-061 Phase 1: Clean Conversation Token Contract Implementation & Versioned Serialization.

Defines:
- Canonical Token Contract V2:
  * BOS = 0 (<BOS>)
  * EOS = 1 (<EOS>) [Exclusively for assistant utterance / document completion]
  * PAD = 2 (<PAD>) [Exclusively for batch sequence padding with -100 loss mask]
- Legacy Compatibility Adapter (V1):
  * Preserves ID2 stopping semantics for checkpoint chakr_38m_conversational_sft.pt
- ConversationSerializerV2:
  * Single-turn serialization
  * Multi-turn serialization (User turns masked with -100, Assistant turns supervised including <EOS>)
  * Batch padding with attention mask generation
  * Variable-length sequence packing
"""

import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional, Union

BOS_TOKEN_ID = 0
EOS_TOKEN_ID = 1
PAD_TOKEN_ID = 2


class ConversationSerializerV2:
    """Version 2 Clean Token Contract Serializer."""

    def __init__(self, tokenizer, max_seq_len: int = 256):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.bos_token_id = BOS_TOKEN_ID
        self.eos_token_id = EOS_TOKEN_ID
        self.pad_token_id = PAD_TOKEN_ID

    def serialize_single_turn(self, prompt: str, response: str) -> Tuple[List[int], List[int]]:
        """Serializes a single-turn prompt-response pair.
        Returns: (input_ids, labels)
        Prompt tokens receive label -100 (unsupervised).
        Response tokens + EOS receive supervised labels.
        """
        p_text = f"User: {prompt.strip()}\nAssistant:"
        r_text = f" {response.strip()}"

        p_tokens = self.tokenizer.encode(p_text)
        r_tokens = self.tokenizer.encode(r_text) + [self.eos_token_id]

        total_len = len(p_tokens) + len(r_tokens)
        if total_len > self.max_seq_len:
            # Enforce headroom: truncate prompt from left, preserve response
            avail_p = self.max_seq_len - len(r_tokens)
            if avail_p > 10:
                p_tokens = p_tokens[-avail_p:]
            else:
                p_tokens = p_tokens[:10]
                r_tokens = r_tokens[: (self.max_seq_len - len(p_tokens) - 1)] + [self.eos_token_id]

        input_ids = p_tokens + r_tokens
        labels = [-100] * len(p_tokens) + r_tokens
        return input_ids, labels

    def serialize_multi_turn(self, turns: List[Dict[str, str]]) -> Tuple[List[int], List[int]]:
        """Serializes a multi-turn conversation tree.
        turns: [{'role': 'user'|'assistant', 'content': str}, ...]
        Returns: (input_ids, labels)
        All user turns receive label -100.
        All assistant turns + EOS receive supervised labels.
        """
        input_ids = []
        labels = []

        for idx, turn in enumerate(turns):
            role = turn["role"].lower()
            content = turn["content"].strip()

            if role == "user":
                # Prepend newline if not first turn
                prefix = "\n" if len(input_ids) > 0 else ""
                u_text = f"{prefix}User: {content}\nAssistant:"
                u_tokens = self.tokenizer.encode(u_text)
                input_ids.extend(u_tokens)
                labels.extend([-100] * len(u_tokens))
            elif role == "assistant":
                a_text = f" {content}"
                a_tokens = self.tokenizer.encode(a_text) + [self.eos_token_id]
                input_ids.extend(a_tokens)
                labels.extend(a_tokens)

        # Enforce max_seq_len truncation from left if needed
        if len(input_ids) > self.max_seq_len:
            input_ids = input_ids[-self.max_seq_len:]
            labels = labels[-self.max_seq_len:]

        return input_ids, labels

    def pad_batch(
        self,
        batch: List[Tuple[List[int], List[int]]],
        pad_to_max: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pads a batch of (input_ids, labels) tuples.
        Returns:
            input_ids_tensor: [B, max_len]
            labels_tensor: [B, max_len]
            attention_mask: [B, max_len] (1 for active tokens, 0 for PAD)
        """
        if pad_to_max:
            target_len = self.max_seq_len
        else:
            target_len = min(self.max_seq_len, max(len(x[0]) for x in batch))

        batch_input_ids = []
        batch_labels = []
        batch_masks = []

        for inp, lbl in batch:
            cur_len = len(inp)
            if cur_len > target_len:
                padded_inp = inp[:target_len]
                padded_lbl = lbl[:target_len]
                mask = [1] * target_len
            else:
                pad_len = target_len - cur_len
                padded_inp = inp + [self.pad_token_id] * pad_len
                padded_lbl = lbl + [-100] * pad_len
                mask = [1] * cur_len + [0] * pad_len

            batch_input_ids.append(padded_inp)
            batch_labels.append(padded_lbl)
            batch_masks.append(mask)

        return (
            torch.tensor(batch_input_ids, dtype=torch.long),
            torch.tensor(batch_labels, dtype=torch.long),
            torch.tensor(batch_masks, dtype=torch.long)
        )


class LegacyInferenceAdapterV1:
    """Compatibility adapter for ChakrGenesis38M checkpoint trained under legacy CV-24H ID2 delimiter."""

    def __init__(self):
        self.stop_token_ids = {1, 2}
        self.legacy_delimiter_id = 2
        self.canonical_eos_id = 1

    def should_stop(self, generated_token: int) -> bool:
        return generated_token in self.stop_token_ids


class PureInferenceEngineV2:
    """Strict V2 Inference Stopping Engine where ONLY Token 1 (EOS) terminates generation."""

    def __init__(self):
        self.stop_token_ids = {1}
        self.pad_token_id = 2

    def should_stop(self, generated_token: int) -> bool:
        # Strictly halt ONLY on canonical EOS (Token 1)
        # Token 2 (PAD) will NEVER halt generation
        return generated_token in self.stop_token_ids
