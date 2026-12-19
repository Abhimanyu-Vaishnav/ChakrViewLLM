# NR-101 Pointer Alignment & Ablation Report

**Harness:** `experiments/nr101/pointer_diagnostics.py`  
**Ablation Script:** `experiments/nr101/ablation_experiments.py`  
**Results:** `reports/nr101/NR101_ABLATION_RESULTS.json`

## Key Finding: `p_gen` Suppresses Copying Even Under 100% Pointer Lock

In `ablation_experiments.py`, we masked all source tokens except `WD-1241` (`identifier_only_src_mask`), forcing `first_tok_ptr_hit = True` (`100%` pointer alignment):

| Checkpoint | Condition | `ptr_hit` | `first_p_gen` | `exact_match` | Raw Output |
|---|---|---:|---:|---:|---|
| `nr092_ep3` | `full_unmasked` | `False` | `0.9994` | `False` | `"I separates not sure, that wasn't provided."` |
| `nr092_ep3` | `identifier_only_src_mask` | `True` | `0.9962` | `False` | `"I separates not sure, that wasn't provided."` |
| `nr097_best` | `full_unmasked` | `False` | `0.9970` | `False` | `"I don't know; no o41"` |
| `nr097_best` | `identifier_only_src_mask` | `True` | `0.9805` | `False` | `"I don't know; no 121"` |

**Conclusion:** Even when `copy_attn` is 100% focused on the exact identifier, `p_gen >= 0.98` suppresses `p_copy` and forces vocabulary abstention.
