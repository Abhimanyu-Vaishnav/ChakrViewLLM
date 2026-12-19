# NR-122 Signal Validation Report

**Final Verdict:** `SIGNAL_SEPARATION_WEAK`  
**No ChakrView training | 0 ChakrView optimizer steps | No checkpoint modifications**

---

## 1. Dataset (`dataset_manifest.json`)
- `500` fresh controlled examples (`100` each: `KNOWN`, `UNKNOWN`, `DISTRACTOR`, `SUPERSEDED`, `MULTI_ENTITY`) across 5 seeds (`12201`–`12205`), split `300` analysis / `200` validation.

## 2. Linear Probe & Representation Results (`linear_probe_results.json`, `representation_metrics.json`)
- `known_vs_unknown_val_acc`: **`1.0000`** (`100%` separable)
- `known_vs_distractor_val_acc`: **`0.4750`** (**chance**, below `0.50` majority baseline)
- Cosine similarities (validation): `known_vs_unknown = 0.7087`, `known_vs_distractor = 0.7314`, `known_vs_superseded = 0.7616`.
- `mean_first_p_gen`: `KNOWN=1.0`, `UNKNOWN=1.0`, `DISTRACTOR=1.0`, `SUPERSEDED=0.9999`, `MULTI_ENTITY=0.9459`.

## 3. Decision
Because a linear probe on frozen `backbone` `dec_h` achieves only **`47.5%`** on `KNOWN` vs `DISTRACTOR`, **unfreezing the top 2 transformer layers of `ChakrGenesis38M` IS scientifically justified**.
