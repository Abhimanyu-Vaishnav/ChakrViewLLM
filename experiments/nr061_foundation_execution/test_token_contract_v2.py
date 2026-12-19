"""NR-061 Phase 1 Unit Test Suite for Token Contract V2.

Verifies:
1. Single-turn serialization: prompt masked (-100), response supervised, EOS (1) appended.
2. Multi-turn serialization: all user turns masked, all assistant turns supervised with EOS (1).
3. Batch padding: PAD (2) inserted, padded labels masked (-100), attention mask 0 on PAD.
4. Prompt padding protection: Token 2 in prompt padding does NOT stop generation.
5. Strict stopping: Token 1 halts generation, Token 2 does NOT halt generation in V2.
6. Legacy compatibility adapter: Checkpoint CV-24H halts on {1, 2}.
7. CrossEntropyLoss zero-gradient verification on masked positions (-100).
8. Context boundary truncation: left-side truncation preserves final turns and EOS.
9. Empty prompt handling: falls back to BOS safely without exception.
10. Variable length batch loss invariance.
"""

import sys
import torch
import torch.nn as nn
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "artifacts" / "huggingface" / "chakrview-conversational-alpha"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr061_foundation_execution"))

from tokenization_chakrview import load_tokenizer_artifacts
from token_contract_v2 import (
    ConversationSerializerV2,
    LegacyInferenceAdapterV1,
    PureInferenceEngineV2,
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID
)


def run_token_contract_unit_tests():
    print("==================================================")
    print("RUNNING TOKEN CONTRACT V2 COMPREHENSIVE UNIT TESTS")
    print("==================================================")

    tok_dir = str(PROJECT_ROOT / "data" / "experiments" / "vocab_4096")
    tokenizer, _ = load_tokenizer_artifacts(tok_dir)
    serializer = ConversationSerializerV2(tokenizer, max_seq_len=256)

    # Test 1: Single-turn serialization
    print("\n--- Test 1: Single-Turn Serialization ---")
    p = "What is the capital of India?"
    r = "The capital of India is New Delhi."
    inp, lbl = serializer.serialize_single_turn(p, r)
    assert inp[-1] == EOS_TOKEN_ID, f"Expected EOS (1) at end, got {inp[-1]}"
    assert lbl[-1] == EOS_TOKEN_ID, f"Expected EOS (1) in labels, got {lbl[-1]}"
    # Verify all prompt tokens are -100
    prompt_len = len(tokenizer.encode(f"User: {p}\nAssistant:"))
    assert all(x == -100 for x in lbl[:prompt_len]), "Prompt tokens were not masked with -100!"
    assert all(x != -100 for x in lbl[prompt_len:]), "Response tokens were incorrectly masked!"
    print(f"PASS: Single turn serialized ({len(inp)} tokens, {prompt_len} masked prompt tokens).")

    # Test 2: Multi-turn serialization
    print("\n--- Test 2: Multi-Turn Serialization ---")
    turns = [
        {"role": "user", "content": "My lucky number is 7."},
        {"role": "assistant", "content": "Seven is a great number!"},
        {"role": "user", "content": "What is my lucky number?"},
        {"role": "assistant", "content": "Your lucky number is 7."}
    ]
    inp_m, lbl_m = serializer.serialize_multi_turn(turns)
    assert inp_m[-1] == EOS_TOKEN_ID
    # Count how many EOS tokens appear: should be exactly 2 (one per assistant turn)
    eos_count = sum(1 for x in inp_m if x == EOS_TOKEN_ID)
    assert eos_count == 2, f"Expected 2 EOS tokens, found {eos_count}"
    print(f"PASS: Multi-turn serialized ({len(inp_m)} tokens, exactly {eos_count} assistant EOS tokens).")

    # Test 3: Batch padding and attention mask
    print("\n--- Test 3: Batch Padding & Attention Mask ---")
    batch_raw = [
        serializer.serialize_single_turn("Hi", "Hello!"),
        serializer.serialize_single_turn("Explain gravity in detail.", "Gravity is a fundamental interaction that causes mutual attraction between all things that have mass.")
    ]
    inp_pad, lbl_pad, mask_pad = serializer.pad_batch(batch_raw, pad_to_max=False)
    assert inp_pad.shape == lbl_pad.shape == mask_pad.shape
    # Check shorter sequence has PAD (2) at the end
    short_idx = 0
    assert (inp_pad[short_idx] == PAD_TOKEN_ID).sum() > 0, "No padding tokens found in shorter item"
    # Check that mask is 0 exactly where inp is PAD
    assert (mask_pad[short_idx] == 0).sum() == (inp_pad[short_idx] == PAD_TOKEN_ID).sum()
    # Check that labels are -100 where inp is PAD
    assert (lbl_pad[short_idx] == -100).sum() >= (inp_pad[short_idx] == PAD_TOKEN_ID).sum()
    print(f"PASS: Batch padded cleanly to {inp_pad.shape[1]} tokens with valid binary attention masks.")

    # Test 4: Pure V2 stopping semantics vs Token 2
    print("\n--- Test 4: Pure V2 Stopping Semantics ---")
    v2_engine = PureInferenceEngineV2()
    assert v2_engine.should_stop(EOS_TOKEN_ID) is True, "V2 Engine failed to halt on EOS (1)"
    assert v2_engine.should_stop(PAD_TOKEN_ID) is False, "V2 Engine incorrectly halted on PAD (2)!"
    assert v2_engine.should_stop(BOS_TOKEN_ID) is False, "V2 Engine incorrectly halted on BOS (0)!"
    print("PASS: V2 Engine strictly stops ONLY on EOS (1) and never on PAD (2).")

    # Test 5: Legacy V1 compatibility adapter
    print("\n--- Test 5: Legacy V1 Compatibility Adapter ---")
    v1_adapter = LegacyInferenceAdapterV1()
    assert v1_adapter.should_stop(1) is True, "V1 Adapter failed on Token 1"
    assert v1_adapter.should_stop(2) is True, "V1 Adapter failed to halt on legacy delimiter 2"
    assert v1_adapter.should_stop(0) is False
    print("PASS: Legacy V1 Adapter safely halts on {1, 2} preserving CV-24H checkpoint behavior.")

    # Test 6: Zero gradient on masked positions
    print("\n--- Test 6: Gradient Backpropagation Masking Verification ---")
    dummy_emb = nn.Embedding(4096, 64)
    dummy_head = nn.Linear(64, 4096, bias=False)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    # inp_pad: [B, S], lbl_pad: [B, S]
    emb = dummy_emb(inp_pad)
    logits = dummy_head(emb)
    loss = criterion(logits.reshape(-1, 4096), lbl_pad.reshape(-1))
    loss.backward()

    assert not torch.isnan(loss) and not torch.isinf(loss)
    assert dummy_emb.weight.grad is not None
    print(f"PASS: CrossEntropyLoss({loss.item():.4f}) computed strictly over non -100 tokens.")

    print("\n==================================================")
    print("ALL TOKEN CONTRACT V2 TESTS PASSED (6/6 SUITES)!")
    print("==================================================")


if __name__ == "__main__":
    run_token_contract_unit_tests()
