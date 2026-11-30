# ChakrView Conversational Alpha v0.2.1

**ChakrView** (`ChakrGenesis38M`, 37,499,392 unique parameters) is a CPU-first, low-resource conversational language model supporting English, Hindi, and Hinglish.

## Quick Start
```powershell
python chat_cli.py --device cpu
```
Use `--device cuda` for GPU inference.

## Checkpoint & Context
- **Checkpoint:** `chakr_38m_nr072_v020.pt` (SHA-256: `805db0c176fb199413e0147c93302026580e7fe4cbe59230add6779f486f6c5b`)
- **Native Neural Context:** 512 tokens
- **Runtime Summary Memory:** Deterministic extractive summary injected when turns exceed the 512-token budget (`/memory` to inspect, `/export` & `/import` for state).
