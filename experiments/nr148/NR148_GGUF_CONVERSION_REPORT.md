# NR-148 GGUF Conversion Report

**Status:** `BLOCKED` (`NOT_SUPPORTED_CUSTOM_COPY_HEAD`)  
- `ChakrCopyAwareModel` (`ChakrGenesis38M` + `PointerCopyGateHead`) relies on source-position pointer attention, `p_gen` gating, and `scatter_add_` over prompt tokens.
- Standard `llama.cpp` GGUF architectures do not support `PointerCopyGateHead` without custom runtime kernels.
- No unverified GGUF conversion was fabricated or claimed.
