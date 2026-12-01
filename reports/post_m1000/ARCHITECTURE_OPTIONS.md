# Architecture Options Review

| Option | Expected Benefit | Parameter Impact | Compatibility with NR-072 | Risk |
|---|---|---|---|---|
| **A. Copy-aware training objective (e.g., first-token upweighting)** | Improves initial copy-token selection | `0` | 100% compatible | Moderate |
| **B. Pointer-generator / copy-gate head** | Direct vocabulary + context copy distribution | `+~0.5M` | Requires new head | High (architecture change) |
| **C. Context-representation / slot-tagging** | Explicit entity markers in prompt | `0` | 100% compatible | Low |
| **D. Larger capacity (e.g., 100M+)** | Stronger induction heads | `+60M+` | Incompatible with 38M ckpt | Exceeds 6GB VRAM budget |
