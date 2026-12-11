# NR-095 Gate Calibration Report
- **125 Failed NR-093 Cases (`FactStore` Disabled):**
  - `nr089_best`: `mean_p_gen = 0.9285`, `median_p_gen = 0.9841`
  - `nr092_ep3`: `mean_p_gen = 0.8115`, `median_p_gen = 0.9219`
- **Finding:** On unseen prefixes (`NX-`, `VLT-`, `MTR-`, `QNT-`) and unseen nouns (`vault key`, `badge`), `p_gen` stays `> 0.81` (`median > 0.92`), keeping the copy gate closed.
- **Status:** `NR095_DIAGNOSTIC_ONLY — TRAINING_NOT_LAUNCHED`
