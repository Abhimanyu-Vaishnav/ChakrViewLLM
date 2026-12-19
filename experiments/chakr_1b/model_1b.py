"""Phase 2: ChakrGenesis1B (~1.0B parameter) Transformer architecture."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from chakrview.modeling_chakrview import ChakrViewConfig, ChakrViewForCausalLM


def build_1b_model(vocab_size: int = 4096) -> ChakrViewForCausalLM:
    cfg = ChakrViewConfig(
        vocab_size=vocab_size,
        d_model=1536,
        n_layers=24,
        n_heads=16,
        d_ff=6144,
        max_seq_len=1024,
        dropout=0.0,
    )
    return ChakrViewForCausalLM(cfg)


if __name__ == "__main__":
    m = build_1b_model()
    print(f"ChakrGenesis1B params: {sum(p.numel() for p in m.parameters()):,}")
