# 02 — Neural Architecture & Information Flow Audit (CV-0101 to CV-0200)
- **Architecture:** `ChakrGenesis38M` (`~38M` parameters, causal Transformer with RoPE, tied embeddings).
- **Information Flow:** `User input -> ConversationManager._format_turns() -> vocab_4096 -> ChakrGenesis38M -> greedy/sampled decoding`.
- **Finding:** Short-context information reaches the model intact (`identifier_present_in_prompt = True`, tokenizer `9/9` exact), but 38M attention heads lack generalizable zero-shot copy induction over unseen subword-split identifiers.
