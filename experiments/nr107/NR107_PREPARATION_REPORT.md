# NR-107 Stage A Preparation Report

**Final Status:** `READY_FOR_TRAINING_APPROVAL`  
**Training Launched:** NO  
**Checkpoints Modified:** NO  
**Protected Hashes Intact:** YES (`nr097_best`: `ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f`)

---

## 1. Stage A Gate Results
- `prepare_nr107.py`: `2,000` train (`1,172` copy / `828` vocab, `500` superseded spans), `300` validation, `300` test, `0` leakage against NR-093 and NR-097 held-out.
- `train_nr107.py`: `NR107_STAGE_A_PREFLIGHT_OK — TRAINING_NOT_LAUNCHED`.
- `test_nr107_stage_a.py`: **4/4 tests passed (`OK`)** — superseded pointer loss, gate BCE masking, frozen backbone dry run, and parent hash/manifest verification.

## 2. Recommended Configuration (`experiments/nr107/config.json`)
- **Parent:** `checkpoints/nr097/chakr_38m_nr097_best.pt`
- **Trainable:** `model.copy_head` (`PointerCopyGateHead`) only (`backbone` frozen)
- **Hyperparameters:** `lr=2e-5`, `gate_loss_weight=0.25`, `superseded_loss_weight=0.10`, `max_epochs=3`, `batch_size=4`, `grad_accum_steps=4`, `max_seq_len=256`, `seed=10701`
- **Expected Runtime / VRAM:** `~40s` / `< 750 MB` on RTX A1000 6GB.
