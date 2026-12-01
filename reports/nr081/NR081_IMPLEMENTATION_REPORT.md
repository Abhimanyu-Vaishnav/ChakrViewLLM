# NR-081 Implementation Report
- **Module:** `experiments/nr081/copy_supervision.py` (`compute_copy_gate_and_attention_loss`)
- **Tests:** `experiments/nr081/test_nr081_supervision.py` (`4/4` passed, finite gradients verified on CUDA).
- **Isolation:** NR-079, NR-078, NR-072, and `vocab_4096` remain untouched.
