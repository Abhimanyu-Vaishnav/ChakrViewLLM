# NR-109 Final Report: Relevance-Aware Copy Mechanism

**Final Status:** `RELEVANCE_DESIGN_READY`  
**Training Launched:** NO | **Optimizer Steps:** 0 | **Protected Checkpoints Modified:** NO

---

## 1. Verified Checkpoint Hashes
- `nr097_best`: `ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f`
- `nr105_best`: `ef849a0c82248b224995992fc2d54227546cb815937d8b24bf13b646dcae6cfb`
- `nr107_best`: `16bdb2d9d23f1fe52b75964fa5cf6d9ef3e3ffe2e4f5eb7f900eca480d0cb71e`

---

## 2. Relevance-Label Contract
- `RELEVANT_COPY` (`r_j = 1.0`, `p_gen = 0.0`): Source identifier explicitly answers the current question.
- `SUPERSEDED` (`r_j = 0.0`): Identifier replaced by a later correction.
- `IRRELEVANT` (`r_j = 0.0`): Identifier present in context but unrelated to the current question.
- `UNKNOWN` (`p_gen = 1.0`): Required fact absent; must abstain via vocabulary.
- `VOCABULARY` (`p_gen = 1.0`): General conversational/known vocabulary response.

---

## 3. Architecture Comparison

| Option | Formulation | Extra Params | Inference Overhead | Distinguishes Irrelevant vs Superseded |
|---|---|---:|---|---|
| **A. Relevance-Masked Pointer Attention** | `attn' = softmax(scores + log(r_j))` | `1,025` | `< 1%` | Yes (via `r_j = 0` supervision) |
| **B. Separate Learned Relevance Gate** | `p_copy_eff = max_j(r_j) * p_copy` | `1,025` | `< 1%` | Partially (global gate only) |
| **C. Joint Relevance + `p_gen` Gating (Recommended)** | `r_j = sigmoid(W_r [dec_h; enc_h_j])`, `attn' = norm(copy_attn * r_j)` + `p_gen` | `1,025` | `< 1%` | **Yes** (per-token suppression + global `p_gen`) |

---

## 4. Dry-Run Validation (`experiments/nr109/NR109_FORENSICS.json`)
- `ExperimentalRelevanceGate(hidden_size=512)`: `1,025` trainable params, `rel_prob_shape = [2, 16]`, `norm_attn_shape = [2, 16]`, `loss_finite = true`, `grad_finite = true`, `optimizer_steps = 0`.
- Estimated RTX A1000 6GB VRAM: `< 750 MB` (frozen `backbone` + `copy_head` + `ExperimentalRelevanceGate`).
