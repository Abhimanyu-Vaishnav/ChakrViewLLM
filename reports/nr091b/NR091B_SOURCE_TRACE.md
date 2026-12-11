# NR-091B Source Trace
`Input prompt -> ConversationManager._format_turns() -> vocab_4096.encode() -> ChakrGenesis38M (backbone + final_norm hook) -> PointerCopyGateHead(dec_hidden, enc_hidden, vocab_logits, src_ids, src_mask) -> p_final -> generate_greedy()`
- Files: `pointer_copy_head.py`, `nr079_model.py`, `copy_supervision.py`, `conversation_manager.py`.
