# NR-070 — PRODUCTION SFT ARCHITECTURE TRACE

1. **Root Cause of Mismatch:** `chakrview/training/sft_engine.py` previously hardcoded `ChakrMicro(ModelConfig(max_seq_len=512))` (the legacy Stage D model), whereas the 38M checkpoints (`chakr_chakrgenesis38m_stage1_final.pt`, `chakr_38m_conversational_sft.pt`) use `ChakrGenesis38M` (`artifacts/huggingface/chakrview-conversational-alpha/modeling_chakrgenesis.py`) with `out_proj`/`gate_proj`/`up_proj`/`down_proj` naming.
2. **Resolution:** Updated `SFTConfig` in `chakrview/training/sft_engine.py` to default `model_arch: str = "ChakrGenesis38M"` and instantiate `ChakrGenesis38M(Genesis38MConfig(max_seq_len=self.config.max_seq_len))` while preserving `ChakrMicro` only when `model_arch="ChakrMicro"` is explicitly passed.
3. **Strict Load Verification:** `stage1_nr058b/chakr_chakrgenesis38m_stage1_final.pt` loads with `strict=True`, `37,499,392` unique parameters, and `tied_embeddings=True`.
