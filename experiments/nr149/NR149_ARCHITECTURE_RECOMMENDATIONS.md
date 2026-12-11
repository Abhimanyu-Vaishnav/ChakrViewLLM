# NR-149 Architecture Recommendations

- **Recommended Next Architecture (ChakrView v1.0):** Replace single-head `PointerCopyGateHead` with multi-head cross-attention / RoPE-aligned copy attention or scale `ChakrGenesis` capacity (`100M+` params) trained from scratch on diverse multi-turn dialogue.
