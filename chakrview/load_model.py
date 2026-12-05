"""Checkpoint and canonical tokenizer loader for ChakrView."""
import sys
from typing import Optional, Tuple

import torch

from .config import InferenceConfig, ROOT

PKG_DIR = ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

from modeling_chakrgenesis import ChakrGenesis38M, Genesis38MConfig
from tokenization_chakrview import load_tokenizer_artifacts


def resolve_device(device_pref: str = "auto") -> str:
    if device_pref == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_pref


def load_chakrview(config: Optional[InferenceConfig] = None) -> Tuple[ChakrGenesis38M, object, str]:
    cfg = config or InferenceConfig()
    device = resolve_device(cfg.device)
    if not cfg.checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {cfg.checkpoint_path}")
    if not cfg.tokenizer_dir.exists():
        raise FileNotFoundError(f"Tokenizer directory not found: {cfg.tokenizer_dir}")

    tok = load_tokenizer_artifacts(str(cfg.tokenizer_dir))[0]
    model = ChakrGenesis38M(Genesis38MConfig()).to(device)
    st = torch.load(str(cfg.checkpoint_path), map_location=device, weights_only=True)
    state_dict = st["model_state_dict"] if isinstance(st, dict) and "model_state_dict" in st else st
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, tok, device
