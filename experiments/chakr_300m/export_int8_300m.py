"""Export ChakrGenesis300M to INT8 dynamic quantized format for CPU / edge devices."""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG_DIR))

from model_300m import build_300m_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoints/chakr_300m/chakr_300m_sft.pt")
    parser.add_argument("--out", type=str, default="checkpoints/chakr_300m/chakr_300m_int8.pt")
    args = parser.parse_args()

    model = build_300m_model().cpu().eval()
    st = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(st["model_state_dict"])

    q_model = torch.ao.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": q_model.state_dict()}, out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported INT8 quantized model to {out_path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
