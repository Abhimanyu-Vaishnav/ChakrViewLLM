# NR-096 Source Alignment Report
- **Probes (`chakr_38m_nr092_ep3.pt`):**
  - `seen_prefix` (`CV-4821`): `top_pos_token = "8"`, `p_gen = 0.5148`
  - `unseen_prefix` (`NX-4821`): `top_pos_token = "N"` (pos `10`), `p_gen = 0.8918`
  - `repeated_id` (`NX-4821`): `top_pos_token = "2"` (pos `24`), `p_gen = 0.6274`
- **Finding:** `PointerCopyGateHead` attends to tokens inside the target identifier (`"N"`, `"8"`, `"2"`), but `p_gen = 0.8918` on unseen prefixes/nouns suppresses the copy pathway.
- **Status:** `NR096_DIAGNOSTIC_ONLY — TRAINING_NOT_LAUNCHED`
