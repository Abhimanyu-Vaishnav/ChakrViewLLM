# ChakrView 30-Day Conversational Model Development — Final Handover Report

- **Best Checkpoint:** `experiments/nr082/checkpoints/chakr_38m_nr082_best.pt` (`38,024,705` params)
- **Locked 200-Case Neural-Only Benchmark (`FactStore` Disabled):**
  - `NR-072`: `0/200 (0.0%)`
  - `M1000 Exp1`: `18/200 (9.0%)`
  - `M1000 Exp2`: `40/200 (20.0%)`
  - `M1000 Exp3`: `41/200 (20.5%)`
  - `NR-079`: `57/200 (28.5%)`
  - `NR-082`: **`115/200 (57.5%)`** (`abstention: 40/40`, `multi_entity: 37/40`, `immediate_copy: 21/40`, `correction: 16/40`, `delayed_recall: 1/40`)
- **Gate Separation:** `mean_p_gen_recall = 0.5724` vs `mean_p_gen_abstention = 0.9991`.
- **Classification:** **Context-aware conversational prototype** (substantial neural copy & multi-entity breakthrough from `0% -> 57.5%`, but `delayed_recall` at `1/40` remains weak; release decision deferred to project owner).
- **Hardware:** Trained and evaluated on `NVIDIA RTX A1000 6GB Laptop GPU` (`<1.5 GB` peak VRAM).
