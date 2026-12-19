# NR-104 Hugging Face Private Archive Report

**Status:** `BLOCKED_AT_UPLOAD` (Authentication/CLI unavailable)

- **Check 1 (`hf auth whoami`):** `hf` CLI is not installed in the local environment.
- **Check 2 (`huggingface_hub.HfApi().whoami()`):** `ModuleNotFoundError: No module named 'huggingface_hub'` in `.venv_gpu`.
- **Action Taken:** Stopped the upload portion per protocol without requesting or exposing any access token.
- **Local Artifacts Verified & Ready for Upload:**
  - `checkpoints/nr097/chakr_38m_nr097_best.pt` (`ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f`)
  - `checkpoints/nr102/chakr_38m_nr102_best.pt` (`52fbac02a4eccca4de3f2eb7ab68d51e374fd81fea96ec05ad71c0fc3ba017dc`)
  - `release/chakrview-conversational-alpha-v0.2.0/vocab_4096/`
  - `chakrview/`, `MODEL_CARD.md`, `reports/nr100/`–`reports/nr103/`
