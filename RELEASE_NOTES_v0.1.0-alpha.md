# ChakrView v0.1.0-alpha — Developer Preview

**ChakrView (`ChakrGenesis300M`)** is a **253M-parameter Small Language Model (SLM)** built from scratch for low-resource hardware, paired with a deterministic tool-augmented agent layer.

> **Status:** Early Alpha (`v0.1.0-alpha`). This release is intended for developers and builders following the project in public. The tool layer is verified (`100/100` automated checks), while open-ended multi-turn chat is still improving as pretraining scales beyond 20K steps.

---

## Highlights & Verified Capabilities
- **From-Scratch Transformer (`ChakrGenesis300M`):** `253,031,680` parameters, 20,000 pretraining steps (`cosmopedia`) + 3,000 multi-turn SFT steps (`HuggingFaceH4/ultrachat_200k`).
- **INT8 Edge Export:** `chakr_300m_int8.pt` (`261.7 MB`) via dynamic quantization for low-resource CPU/edge testing.
- **Exact Arithmetic & Hinglish Word-Math:** Deterministic local evaluator (`99 + 99`, `seven minus 2`, `99 minus 40 plus two`, `99 me 99 jod de`).
- **Typo & Grammar Normalizer:** Handles common typos and Hinglish shorthand before routing.
- **Automatic Natural-Language Tool Routing:** Just type normally (`search elon musk`, `set thinking to high`, `turn humor on`, `read docs/file.md`, `run python print(2+2)`).
- **Multi-Source Web Verification:** Cross-checks DuckDuckGo + Wikipedia with a confidence gate before saving to Permanent Memory.
- **4-Tier Memory:** Permanent (`learned_facts.jsonl`), User-scoped (`/user <name>`), and Session/Temporary context.
- **Universal File Read/Write/Summarize:** `/doc`, `/write`, `/summarize` with zero-hallucination extractive summaries.
- **Coding Agent Helpers:** `/run_py` (5s timeout sandbox) and `/edit_py`.
- **Voice Mode & Local Web UI:** `voice_chat.py` and zero-dependency `web_ui.py` (`http://127.0.0.1:7860`).
- **Offline RL & Distributed Node:** `dpo_300m.py` and `cluster_node.py` (Phase 4 blueprint).
- **Phase 2 Blueprint:** `experiments/chakr_1b/model_1b.py` (~1B parameter architecture).

## Quickstart
```bash
# 1. Interactive Agent CLI (auto-downloads chakr_300m_sft.pt from HF Hub)
python experiments/chakr_300m/chat_300m.py

# 2. Local Web UI
python experiments/chakr_300m/web_ui.py

# 3. Voice Mode (optional pyttsx3 / speech_recognition)
python experiments/chakr_300m/voice_chat.py

# 4. Run smoke tests
pytest tests/test_chakr300m_smoke.py -v
```

## Checkpoints
- **Hugging Face Hub:** `AbhimanyuVaishnav/chakr-300m-ckpt`
  - `chakr_300m_latest.pt` (20K pretraining steps)
  - `chakr_300m_sft.pt` (3K multi-turn SFT steps, `1.01 GB`)
  - Local INT8 export: `python experiments/chakr_300m/export_int8_300m.py` (`261.7 MB`)

## Known Limitations (Honest Alpha Notes)
- Base pretraining is currently `~0.32B` tokens (20K steps), so open-ended multi-turn chat and complex code generation can be off-topic.
- GGUF (`llama.cpp`) export is not yet supported for this custom architecture; use `chakr_300m_int8.pt` for CPU/edge testing.
- Live single-turn weight updates are disabled to prevent overfitting; feedback is queued safely in `memory/rl_feedback.jsonl` for offline `dpo_300m.py`.

## Roadmap
- Continue pretraining `ChakrGenesis300M` from 20K → 50K–100K steps.
- Scale multi-turn Hinglish/English conversational SFT & DPO.
- Deploy a public **Hugging Face Space** demo for 1-click browser testing.
