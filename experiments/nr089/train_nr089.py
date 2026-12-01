"""NR-089 Controlled Training Script (Run ONLY after explicit Phase E approval)."""
import json, math, random, sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = PROJECT_ROOT / "release" / "chakrview-conversational-alpha-v0.2.0"
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr079"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nr081"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from modeling_chakrgenesis import Genesis38MConfig
from tokenization_chakrview import load_tokenizer_artifacts
from nr079_model import ChakrCopyAwareModel
from copy_supervision import compute_copy_gate_and_attention_loss
from nr089_config import NR089_CONFIG


def main():
    print("NR-089 training script ready. Config:", NR089_CONFIG)


if __name__ == "__main__":
    main()
