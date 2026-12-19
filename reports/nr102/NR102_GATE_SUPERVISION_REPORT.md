# NR-102 Gate Supervision Report

**Implementation:** `experiments/nr102/train_nr102.py` (`compute_gate_bce_loss`)  
**Unit Test:** `experiments/nr102/tests/test_nr102_prep.py::test_gate_bce_loss_gradients_and_mask` (`OK`)

- `target_p_gen = 0.0` for copyable identifier tokens (`gate_mode == "copy"`).
- `target_p_gen = 1.0` for vocabulary generation and abstention (`gate_mode == "vocab"`).
- `target_p_gen = -1.0` ignored via `valid_mask = gate_targets >= 0.0`.
- `p_gen` is clamped to `[1e-6, 1.0 - 1e-6]` before `F.binary_cross_entropy` for numerical stability.
- Gate loss weight: `0.5` (from `experiments/nr102/config.json`).
