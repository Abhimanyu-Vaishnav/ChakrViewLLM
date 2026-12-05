"""ChakrGenesis 300M Configuration (100% From-Scratch ChakrView Architecture)."""
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(PKG_DIR))

from modeling_chakrgenesis import ChakrGenesis38M


@dataclass
class Genesis300MConfig:
    vocab_size: int = 4096
    max_seq_len: int = 512
    d_model: int = 1024
    n_layers: int = 24
    n_heads: int = 16
    n_kv_heads: int = 8
    d_ff: int = 2816
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = True


def build_300m_model():
    return ChakrGenesis38M(Genesis300MConfig())
