# Model Card — ChakrView Conversational Alpha v0.2.1

- **Model:** `ChakrGenesis38M` (37,499,392 unique parameters, tied `embedding.weight` & `lm_head.weight`)
- **Checkpoint:** `chakr_38m_nr072_v020.pt`
- **Tokenizer:** Canonical Byte-Level BPE (`vocab_size=4096`, `BOS=0`, `EOS=1`, `PAD=2`)
- **Native Context:** 512 tokens
- **Evaluation:** 14-track pure neural = 8/42 (19.05%), tool-assisted = 10/42 (23.81%), held-out multi-turn = 18/18 (100.0%).
- **Limitations:** Alpha 38M model; limited factual recall and arithmetic; not for production use.
