# ChakrView

**ChakrView (`ChakrGenesis300M`)** is a **253M-parameter Small Language Model (SLM)** built from scratch for low-resource hardware, paired with a deterministic tool-augmented agent layer.

> **Latest Release:** `v0.10.0-alpha.2` (Developer Preview). See [RELEASE_NOTES_v0.1.0-alpha.md](RELEASE_NOTES_v0.1.0-alpha.md) for full details, verified capabilities, and honest limitations.

## Quickstart (`ChakrGenesis300M`)

```bash
# 1. Interactive Agent CLI (auto-downloads chakr_300m_sft.pt from HF Hub)
python experiments/chakr_300m/chat_300m.py

# 2. Local Web UI (http://127.0.0.1:7860)
python experiments/chakr_300m/web_ui.py

# 3. Voice Mode (optional pyttsx3 / speech_recognition)
python experiments/chakr_300m/voice_chat.py

# 4. Run smoke tests
pytest tests/test_chakr300m_smoke.py -v
```

## Highlights
- **253M From-Scratch Transformer:** 20,000 pretraining steps (`cosmopedia`) + 3,000 multi-turn SFT steps (`HuggingFaceH4/ultrachat_200k`).
- **INT8 Edge Export:** `python experiments/chakr_300m/export_int8_300m.py` (`261.7 MB` for CPU/edge).
- **Tool-Augmented Agent:** Exact math & Hinglish word-math, typo normalizer, auto natural-language tool routing, multi-source web verification, 4-tier memory, universal file read/write/summarize, `/run_py`, `/edit_py`, and language packs (`100/100` automated tool checks passed).
- **Checkpoints (Hugging Face Hub):** `AbhimanyuVaishnav/chakr-300m-ckpt`

## Legacy & Docs
- Earlier 38M research release (`ChakrGenesis38M`): `python -m chakrview.chat`
- Docs: [docs/INSTALLATION.md](docs/INSTALLATION.md), [docs/QUICKSTART.md](docs/QUICKSTART.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/EVALUATION.md](docs/EVALUATION.md), [docs/LIMITATIONS.md](docs/LIMITATIONS.md), [MODEL_CARD.md](MODEL_CARD.md)
