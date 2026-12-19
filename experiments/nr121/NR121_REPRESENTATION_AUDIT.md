# NR-121 Backbone Representation & Unknown-Information Audit

**Final Verdict:** `GATE_INPUT_SIGNAL_INSUFFICIENT`  
**No training | Zero optimizer steps | No checkpoint modifications**

---

## 1. NR-120 Re-Audit (`nr120_reaudit.json`)
- Fit/validation separation: `VERIFIED (150 cal_fit / 150 cal_val)`
- Held-out overlap: `VERIFIED (0 overlap with NR-093 and NR-097 test)`
- Checkpoint integrity & gate implementation: `VERIFIED`

## 2. Representation Findings (`representation_metrics.json`, `gate_diagnostics.json`)
- `cos_known_vs_distractor`: **`0.9407`**
- `cos_known_vs_superseded`: **`0.9409`**
- `cos_known_vs_unknown`: `0.7662`
- `cos_unknown_vs_distractor`: `0.7143`
- `mean_first_p_gen`: `KNOWN=1.0`, `UNKNOWN=1.0`, `DISTRACTOR=1.0`, `SUPERSEDED=1.0`, `MULTI_ENTITY=0.9782`

## 3. Conclusion
Because `cos(KNOWN, DISTRACTOR) = 0.9407` in the frozen `backbone` final hidden state, a downstream gate operating on frozen `backbone` representations lacks a separable signal between `KNOWN` and `DISTRACTOR`.
