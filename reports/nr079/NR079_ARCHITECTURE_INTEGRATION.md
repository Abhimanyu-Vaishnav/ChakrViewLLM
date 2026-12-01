# NR-079 Architecture Integration

- **Model:** `ChakrCopyAwareModel` (`experiments/nr079/nr079_model.py`)
- **Backbone:** `ChakrGenesis38M` (`37,499,392` params) initialized from `chakr_38m_m1000_exp1_best.pt`
- **Copy Head:** `PointerCopyGateHead` (`+525,313` params; total `38,024,705`)
- **Decoding:** `generate_greedy()` over combined `p_final = p_gen * p_vocab + (1 - p_gen) * p_copy` with `FactStore` disabled.
