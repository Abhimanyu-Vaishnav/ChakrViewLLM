"""Inference configuration for ChakrView."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class InferenceConfig:
    checkpoint_path: Path = ROOT / "checkpoints" / "nr102" / "chakr_38m_nr102_best.pt"
    tokenizer_dir: Path = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0" / "vocab_4096"
    max_new_tokens: int = 48
    device: str = "auto"
