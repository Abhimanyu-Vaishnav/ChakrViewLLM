"""ChakrGenesis 300M Configuration (100% From-Scratch ChakrView Architecture)."""
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(PKG_DIR))

from modeling_chakrgenesis import ChakrGenesis38M, Genesis38MConfig


@dataclass
class Genesis300MConfig(Genesis38MConfig):
    d_model: int = 1280
    n_layers: int = 24
    n_q_heads: int = 20
    n_kv_heads: int = 10
    d_ff: int = 3584


def build_300m_model():
    return ChakrGenesis38M(Genesis300MConfig())
