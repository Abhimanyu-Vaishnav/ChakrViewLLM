# ChakrView — Architecture, Vision & Engineering Roadmap

This document is the **single source of truth** for ChakrView's long-term vision, current implementation, and engineering roadmap so any developer or coding agent can continue seamlessly without losing direction.

---

## 1. Core Mission
Build **ChakrView** from scratch in PyTorch as an **ultra-efficient, low-resource-first conversational AI** that runs smoothly on consumer/old hardware (4–6GB VRAM GPUs, laptops, and edge devices) while delivering high intelligence per parameter.

---

## 2. Current State (v1.0 Foundation)
- **Active Branch:** `exp/cbr-01-conversational-breakthrough`
- **Model:** `ChakrGenesis300M` (`253,031,680` parameters) defined in `experiments/chakr_300m/model_300m.py`
  - `d_model = 1280`, `n_layers = 24`, `d_ff = 3584`
  - **Grouped-Query Attention (GQA):** `n_q_heads = 20`, `n_kv_heads = 10` (`head_dim = 64`)
- **Stage 1 (Pretraining — In Progress):**
  - Script: `experiments/chakr_300m/train_300m_colab.py`
  - Data: `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `streaming=True`)
  - Precision: FP16 Mixed Precision (AMP)
  - Checkpointing: Fault-tolerant resume every 50 steps (`step`, `model_state_dict`, `optimizer_state_dict`)
  - Target: `5000` steps on Kaggle/Colab free GPU before Stage 2 SFT.

---

## 3. Release & Engineering Roadmap

### Phase 1: ChakrView v1.0 (Public Release on GitHub & Hugging Face)
1. Complete Stage 1 pretraining (`5000` steps) on `ChakrGenesis300M`.
2. **Stage 2 (Conversational SFT):**
   - Multi-turn User–Assistant chat (English + Hinglish).
   - Explicit `<think>...</think>` reasoning + self-correction before final answers.
   - Natural humor and clear ChakrView identity.
3. **Evaluation & Release:**
   - Benchmark & live chat verification.
   - Public release of `ChakrView v1.0` weights and code on GitHub & Hugging Face.

### Phase 2: Local Inference Optimization (Context Window & KV Cache)
- **INT8 KV-Cache Quantization:** Cut KV cache VRAM usage by ~50% on top of GQA.
- **Tiered KV Cache (GPU VRAM -> System RAM -> SSD):**
  - Keep active/recent tokens + attention sinks in GPU VRAM for speed.
  - Offload older turns to System RAM and page very old context to SSD.
- **Smart Context Compression:** Summarize older conversation turns into compact memory notes to maintain constant generation speed over long sessions.

### Phase 3: 1-Bit Quantization (BitNet b1.58 Style)
- Train/quantize weights to ternary `{-1, 0, +1}` (1.58-bit) so larger models (1B+ and beyond) fit and run fast on **4–6GB VRAM** and older hardware.

### Phase 4: Intelligence & Autonomous Capabilities
- **Continuous Learning:** Learn from conversation feedback, mistakes, and external docs/libraries.
- **Self-Correction & Awareness:** Recheck and critically evaluate answers before responding.
- **Self-Healing & Permission-Gated Self-Update:** Detect runtime/security issues, test fixes in a sandbox, and apply code updates **only with explicit user permission**.

### Phase 5: Distributed Mesh Computing & Unified Ecosystem
- **Heterogeneous Mesh Cluster:** Pool Raspberry Pis, phones, and laptops over local network into one unified compute fabric (pipeline/tensor sharding).
- **Fault-Tolerant Failover:** Automatic health checks and instant task/layer reassignment if any node disconnects.
- **Unified Smart Control:** Single-app control hub connecting PCs, cars, and smart home/IoT devices.
