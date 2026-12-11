"""Inference configuration for ChakrView (100% independent from-scratch model)."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class InferenceConfig:
    checkpoint_path: Path = ROOT / "checkpoints" / "v1_2" / "chakr_38m_v1_2_best.pt"
    tokenizer_dir: Path = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0" / "vocab_4096"
    max_new_tokens: int = 64
    device: str = "auto"
