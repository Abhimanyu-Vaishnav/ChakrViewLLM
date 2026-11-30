# NR-069 — SFT V5 PRODUCTION EXECUTION PATH

**Entrypoint:** `chakrview/training/sft_engine.py` (`SFTDataset`, `SFTConfig`) & `ChakrGenesis38M` (`artifacts/huggingface/chakrview-conversational-alpha/modeling_chakrgenesis.py`)

1. **SFT V5 JSONL (`data/sft/sft_v5_candidate/splits/sft_v5_train.jsonl`)** -> `SFTDataset._load()`
2. **Tokenizer (`data/experiments/vocab_4096/`)** -> `load_tokenizer_artifacts()` -> `BOS=0`, `EOS=1`, `PAD=2`
3. **Input & Label Construction** -> `[0] + user_tokens + assistant_tokens + [1]`, with prompt & `PAD=2` masked to `-100`
4. **Causal Shift & Loss** -> `logits[:, :-1, :]` vs `labels[:, 1:]` with `cross_entropy(..., ignore_index=-100)`
5. **Optimizer & Checkpoint** -> `AdamW`, `clip_grad_norm_(1.0)`, isolated temporary checkpoint save/reload.
