# NR-105 Next Training Proposal (Copy-Head-Focused Recovery)

- **Primary Hypothesis:** Training `PointerCopyGateHead` at `lr=2e-5` (with `backbone` frozen or `lr=2e-6`) using token-level gate supervision (`gate_loss_weight=0.25`) and 50% NR-097 replay will recover `delayed_recall >= 100/200` and `NR-093 exact_match >= 40/160` without `> 5pp` regression on `correction` or `multi_entity`.
- **Parent Checkpoint:** `checkpoints/nr097/chakr_38m_nr097_best.pt` (`ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f`)
- **Max Epochs:** `3` | **Batch Size:** `4` | **Grad Accum:** `4` | **Max Seq Len:** `256` | **Hardware:** RTX A1000 6GB (`< 1.6 GB` VRAM)
- **Acceptance Targets:** `delayed_recall >= 100/200`, `NR-093 exact_match >= 40/160`, `NR-093 abstention >= 12/15`, `<= 5pp` regression on `correction`, `multi_entity`, `natural_conv`.
