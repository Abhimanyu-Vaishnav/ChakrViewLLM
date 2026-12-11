# NR-106 Final Report: Correction & Abstention Forensic Recovery

**Verdict:** `ROOT_CAUSE_IDENTIFIED`  
**Training Status:** No training, fine-tuning, optimizer steps, or checkpoint modifications were launched.

---

## 1. Verified Checkpoint Hashes
- `nr097_best`: `ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f`
- `nr102_best`: `52fbac02a4eccca4de3f2eb7ab68d51e374fd81fea96ec05ad71c0fc3ba017dc`
- `nr105_best`: `ef849a0c82248b224995992fc2d54227546cb815937d8b24bf13b646dcae6cfb`

---

## 2. Gate & Pointer Diagnostics (`experiments/nr106/NR106_FORENSICS.json`)

| Checkpoint | `correction_20` Passed | `correction_20` `mean_first_p_gen` | `abstention_20` Passed | `abstention_20` `mean_first_p_gen` |
|---|---:|---:|---:|---:|
| `nr097_best` | `10 / 20` | `1.0000` | `3 / 20` | `0.9999` |
| `nr105_best` | `8 / 20` | `0.9928` | `0 / 20` | `0.9749` |

---

## 3. Root-Cause Hypotheses Ranked by Evidence
1. **Copy-Heavy Gate Bias in `NR-105` (`gate_mode == "copy"` ~70% of dataset):** Pushing `p_gen -> 0.0` on `PointerCopyGateHead` lowered `p_gen` globally (`0.9999 -> 0.9749` on `abstention`), causing `nr105_best` to copy/hallucinate instead of abstaining (`45/200 -> 5/200`).
2. **Frozen Backbone + Unmasked Old-Identifier Copying in `correction`:** With `backbone` frozen, `copy_head` could not learn to suppress the *superseded* identifier in `correction` turns (`129/200 -> 98/200`).
3. **Validation-Loss-Only Checkpoint Selection:** `chakr_38m_nr105_best.pt` was selected by lowest `val_loss` (`3.1089` at Ep3) without a regression gate on `abstention` or `correction`.

---

## 4. Recommended NR-107 Design
- Balance `copy` vs `abstention/vocab` gate supervision (`50% / 50%`), add explicit negative pointer-attention supervision on superseded identifiers in `correction` turns, and gate checkpoint selection on `abstention >= 40/200` and `correction >= 120/200`.
