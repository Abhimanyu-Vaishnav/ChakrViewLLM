"""NR-116 ChakrBinary Format Specification (CHAKRBIN_V1)."""

FORMAT_SPEC = {
    "version": "CHAKRBIN_V1",
    "group_size": 128,
    "sign_encoding": {"1": "+1", "0": "-1"},
    "bit_order": "MSB_FIRST",
    "scale_dtype": "float16",
    "effective_bits_per_weight": 1.125,
    "padding_rule": "zero_pad_to_multiple_of_128",
}
