# NR-102 Configuration Review

**Config:** `experiments/nr102/config.json`

- **Parent Checkpoint:** `checkpoints/nr097/chakr_38m_nr097_best.pt` (`ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f`)
- **Max Epochs:** `3`
- **Learning Rate:** `2e-5`
- **Gate Loss Weight:** `0.5`
- **Batch Size / Grad Accum:** `4` / `4` (effective `16`), `max_seq_len = 256` (safe for RTX A1000 6GB VRAM)
- **Seed:** `10201`
- **Isolated Outputs:** `checkpoints/nr102/`, `logs/nr102/`, `data/sft/nr102/`, `reports/nr102/`
