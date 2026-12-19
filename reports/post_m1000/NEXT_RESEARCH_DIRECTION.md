# Next Research Direction

- **Selected Direction:** **Option B (Isolated Experimental Copy-Aware Architecture — Pointer-Generator / Copy-Gate Head)** combined with **Option A (Copy-Token Loss Upweighting)**.
- **Rationale:** Three SFT experiments (`NR-077.3`, `Exp1`, `Exp2`, `Exp3`) proved that standard cross-entropy SFT on 37.5M parameters achieves `100%` abstention (`40/40`) and `0.80` teacher-forced continuation, but cannot reliably trigger free-generation copying of unseen subword-split identifiers (`1/160`). A lightweight pointer/copy gate directly addresses the first-token copy bottleneck without exceeding 6 GB VRAM.
