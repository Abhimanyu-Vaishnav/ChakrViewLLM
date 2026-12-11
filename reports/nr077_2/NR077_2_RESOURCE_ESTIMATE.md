# NR-077.2 Resource Estimate

- **Hardware:** Intel Core i9-13900H | 32 GB RAM | NVIDIA RTX A1000 6 GB VRAM
- **Measured Dry-Run Peak VRAM (`batch_size=2, seq_len=512, fp32`):** **`907.99 MB`** (~14.8% of 6,144 MB VRAM)
- **Estimated Optimizer Overhead (AdamW):** ~450 MB
- **Total Estimated Training VRAM:** ~1.4 GB (fits comfortably on RTX A1000 6 GB)
- **Estimated Steps:** `3,034 / 16 ≈ 190` optimizer steps/epoch (`~570` steps for 3 epochs)
