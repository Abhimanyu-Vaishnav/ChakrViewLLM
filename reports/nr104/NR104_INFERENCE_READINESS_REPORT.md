# NR-104 Inference Readiness Report

- **Package:** `chakrview/` (`__init__.py`, `config.py`, `load_model.py`, `inference.py`, `chat.py`)
- **Smoke Test:** `tests/test_public_inference.py` (`1/1` passed on CPU)
- **Offline & FactStore-Free:** Verified `extract_facts=False` in `ConversationManager`.
- **Note:** Default checkpoint in `chakrview/config.py` is currently `chakr_38m_nr102_best.pt`; for stronger held-out `immediate_copy`/`correction`, `InferenceConfig(checkpoint_path=...)` can point to `checkpoints/nr097/chakr_38m_nr097_best.pt`.
