# Model Card — ChakrView Conversational Alpha v0.1.0

- **Model:** `ChakrGenesis38M` (37,499,392 unique parameters, tied `embedding.weight` & `lm_head.weight`)
- **Base Checkpoint:** `experiments/stage1_nr058b/chakr_chakrgenesis38m_stage1_final.pt`
- **Tokenizer:** Canonical Byte-Level BPE (`vocab_size=4096`, `BOS=0`, `EOS=1`, `PAD=2`)
- **Training Data:** 7,303 dialogues (7,297 single-turn UCIP-14R/17 + 6 curated multi-turn dialogues)
- **Intended Use:** Local research, low-resource CPU/GPU experimentation, and conversational alpha testing.
- **Known Weaknesses:** Small 38M capacity, limited multi-turn training volume, and weak zero-shot factual recall.
