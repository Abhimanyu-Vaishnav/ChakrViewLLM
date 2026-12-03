# Architecture

ChakrView-38M (`ChakrCopyAwareModel`) combines:
1. **`ChakrGenesis38M`**: 38M-parameter decoder-only transformer trained from scratch.
2. **`PointerCopyGateHead`**: Single-head attention pointer-generator (`P_final = p_gen * P_vocab + (1 - p_gen) * P_copy`) over source prompt tokens.
3. **`ConversationManager`**: Deterministic multi-turn prompt serialization with BOS token `0`.
